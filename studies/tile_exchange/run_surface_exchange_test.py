"""Test lake/river surfaces built tile by tile against the one-domain surface; entry point `main()`.

The regions of run_exchange_test.py: the tiles of the grid without overlaps (--grid) as windows of one
set of inputs at --res-arcsec. Each tile's surface is built on its own window by production's code
(`eikonal_runner.compute_tile_lake_river_surface` on per-tile rasters in --out-dir), hop by hop, in three
variants: `lower`, channels entering from lower partners only; `one_round`, also a channel with no other
way to the sea entering from a same-hop partner's first surface; `two_rounds` (production: rules
compute_first/second_lake_river_surface, compute_lake_river_surface), from its second surface. Compared
with the region's one-domain surface on lake/river cells, and through the flood: the tiles solved with
one update per hop layer on each surface against the region solved as one domain on the one-domain
surface, on land. Writes surface_metrics.csv, flood_metrics.csv and quick-look maps to --out-dir.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exchange_test as rx  # noqa: E402
from boundaries import msl_stations, static_level_inputs  # noqa: E402
from config_utils import load_config  # noqa: E402
from eikonal_runner import compute_tile_lake_river_surface  # noqa: E402
from flood_model import local_msl_grid  # noqa: E402
from lake_river_surface import LAND_CODE, lake_river_cells, lake_river_surface, water_surface  # noqa: E402
from rasters import save_lake_river_surface  # noqa: E402

SAME_HOP_ROUNDS = {"lower": 0, "one_round": 1, "two_rounds": 2}  # two_rounds: production
VARIANTS = tuple(SAME_HOP_ROUNDS)
VARIANT_LABELS = {"lower": "Lower only", "one_round": "One round", "two_rounds": "Two rounds"}
SECOND_ROUND_COLOR = "#E69F00"  # Okabe-Ito orange
DEM_NODATA_CM = -32768
MATCH_M = 0.05  # a tile surface within this of the one-domain surface matches it


@dataclasses.dataclass
class Surfaces:
    ground: np.ndarray  # m, lake/river cells of the reachable tiles; NaN elsewhere
    sea_distance: np.ndarray  # m along the channel; NaN where not connected to the sea
    entry_cells: int
    same_hop_entry_cells: int


def surface_settings(config: dict, res_arcsec: int) -> dict:
    """Return simulation.flooding.lake_river_surface with its cell counts scaled to `res_arcsec` cells."""
    settings = dict(config["simulation"]["flooding"]["lake_river_surface"])
    for key in rx.PX_SETTINGS:
        settings[key] = max(1, round(settings[key] * rx.NATIVE_ARCSEC / res_arcsec))
    return settings


def write_tile_inputs(region: rx.Region, window: tuple[int, int, int, int], folder: Path) -> None:
    """Write a tile window's dem.tif (int16 cm, walled cells nodata) and mask.tif as production stores them."""
    r0, r1, c0, c1 = window
    folder.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": r1 - r0, "width": c1 - c0, "count": 1, "crs": rx.CRS,
               "transform": region.transform * Affine.translation(c0, r0)}
    dem = region.dem[r0:r1, c0:c1]
    dem_cm = np.where(dem < rx.WALL_M, np.clip(np.round(dem * 100.0), -32767, 32767), DEM_NODATA_CM)
    with rasterio.open(folder / "dem.tif", "w", dtype="int16", nodata=DEM_NODATA_CM, **profile) as dst:
        dst.write(dem_cm.astype(np.int16), 1)
    with rasterio.open(folder / "mask.tif", "w", dtype="uint8", **profile) as dst:
        dst.write(region.mask[r0:r1, c0:c1], 1)


def tile_surfaces(part: rx.Partition, variant: str, tiles_dir: Path, stations: tuple, k: int, idw_power: float,
                  settings: dict, raster_config: dict) -> Surfaces:
    """Build every reachable tile's surface hop by hop as production does; return them on the region cells."""
    n_tiles = len(part.tile_ids)
    final_paths: dict[int, Path] = {}
    out = Surfaces(np.full(part.owner.shape, np.nan, np.float32), np.full(part.owner.shape, np.nan, np.float32), 0, 0)

    def build(t: int, stage: str, lower: list[Path], same: list[Path]) -> tuple[Path, np.ndarray, np.ndarray, dict]:
        folder = tiles_dir / str(part.tile_ids[t])
        ground, distance, info = compute_tile_lake_river_surface(
            folder / "dem.tif", folder / "mask.tif", stations, k=k, idw_power=idw_power, settings=settings,
            partner_surface_paths=lower, same_hop_surface_paths=same)
        path = folder / variant / stage / "lake_river_surface.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_lake_river_surface(folder / "dem.tif", ground, distance, path, raster_config, settings)
        return path, ground, distance, info

    for h in sorted(set(part.hop[part.hop >= 0].tolist())):
        layer = [t for t in range(n_tiles) if part.hop[t] == h]
        lower = {t: [final_paths[p] for p in sorted(part.partners[t]) if part.hop[p] == h - 1] for t in layer}
        latest: dict[int, Path] = {}
        for r in range(SAME_HOP_ROUNDS[variant] + 1):
            previous, latest, built = latest, {}, {}
            for t in layer:
                same = [previous[p] for p in sorted(part.partners[t]) if part.hop[p] == h] if r else []
                path, ground, distance, info = build(t, f"round{r}", lower[t], same)
                latest[t], built[t] = path, (ground, distance, info)
        for t in layer:
            final_paths[t] = latest[t]
            ground, distance, info = built[t]
            r0, r1, c0, c1 = part.windows[t]
            out.ground[r0:r1, c0:c1] = ground
            out.sea_distance[r0:r1, c0:c1] = distance
            out.entry_cells += info.get("n_lake_river_entry_cells", 0)
            out.same_hop_entry_cells += info.get("n_lake_river_same_hop_entry_cells", 0)
    return out


def surface_rows(name: str, part: rx.Partition, water: np.ndarray, reference: Surfaces,
                 variants: dict[str, Surfaces], cell_km2: float) -> list[dict]:
    """Return per hop (and all hops) the rooted water and the agreement with the one-domain surface."""
    hop_of_cell = np.where(part.owner >= 0, part.hop[np.maximum(part.owner, 0)], -1)
    rows = []
    for hop in [*sorted(set(part.hop[part.hop >= 0].tolist())), "all"]:
        cells = water & ((hop_of_cell >= 0) if hop == "all" else (hop_of_cell == hop))
        ref_rooted = np.isfinite(reference.sea_distance) & cells
        for variant, s in variants.items():
            diff = np.abs(s.ground[cells].astype(np.float64) - reference.ground[cells])
            rooted = np.isfinite(s.sea_distance) & cells
            rows.append({
                "region": name, "hop": hop, "variant": variant, "water_cells": int(cells.sum()),
                "water_km2": cells.sum() * cell_km2,
                "rooted_one_domain_share": ref_rooted.sum() / max(cells.sum(), 1),
                "rooted_share": rooted.sum() / max(cells.sum(), 1),
                "rooted_where_one_domain_is_share": (rooted & ref_rooted).sum() / max(ref_rooted.sum(), 1),
                "match_share": float((diff <= MATCH_M).mean()) if diff.size else np.nan,
                "abs_diff_mean_m": float(diff.mean()) if diff.size else np.nan,
                "abs_diff_p90_m": float(np.percentile(diff, 90)) if diff.size else np.nan,
                "entry_cells": s.entry_cells, "same_hop_entry_cells": s.same_hop_entry_cells,
            })
    return rows


def flood_rows(name: str, scenario: str, level: dict[str, np.ndarray], reference: np.ndarray, region: rx.Region,
               land: np.ndarray, cell_km2: float) -> list[dict]:
    """Return each variant's flooded land against the one-domain solve and against the `lower` tiles."""
    ref_wet = (reference > region.dem) & land
    lower_wet = (level["lower"] > region.dem) & land
    rows = []
    for variant, lv in level.items():
        wet = (lv > region.dem) & land
        hits, miss, extra = wet & ref_wet, ref_wet & ~wet, wet & ~ref_wet
        rows.append({
            "region": name, "scenario": scenario, "variant": variant, "wet_one_domain_km2": ref_wet.sum() * cell_km2,
            "wet_km2": wet.sum() * cell_km2, "miss_km2": miss.sum() * cell_km2, "extra_km2": extra.sum() * cell_km2,
            "csi": hits.sum() / max((hits | miss | extra).sum(), 1),
            "wet_not_lower_km2": (wet & ~lower_wet).sum() * cell_km2,
            "lower_not_wet_km2": (lower_wet & ~wet).sum() * cell_km2,
        })
    return rows


def _blocks(values: np.ndarray, f: int) -> np.ndarray:
    h, w = (values.shape[0] // f) * f, (values.shape[1] // f) * f
    return values[:h, :w].reshape(h // f, f, w // f, f).transpose(0, 2, 1, 3).reshape(h // f, w // f, f * f)


def _signed_extreme(values: np.ndarray, f: int) -> np.ndarray:
    # Per block the value of largest magnitude, so a thin channel's change survives the reduction.
    b = _blocks(values, f)
    pick = np.abs(np.nan_to_num(b)).argmax(axis=2)
    out = np.take_along_axis(b, pick[..., None], axis=2)[..., 0]
    return np.where(np.isfinite(b).any(axis=2), out, np.nan)


def _category_max(categories: np.ndarray, f: int) -> np.ndarray:
    # Per block the highest category (higher draws on top); NaN where none.
    b = _blocks(np.where(np.isfinite(categories), categories, -1.0), f).max(axis=2)
    return np.where(b >= 0, b, np.nan)


def plot_surfaces(name: str, region: rx.Region, part: rx.Partition, water: np.ndarray, reference: Surfaces,
                  variants: dict[str, Surfaces], out: Path, stamp: str) -> None:
    """Draw where the tiles root water as the one domain does, and the surface changes (quick-look)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from figure_style import (A_ONLY_COLOR, AGREE_COLOR, B_ONLY_COLOR, DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH,
                              apply_style, panel_letters, save_figure, write_caption)

    apply_style()
    h, w = part.owner.shape
    f = max(1, max(h, w) // 900)
    t = region.transform
    extent = (t.c, t.c + (w // f) * f * t.a, t.f + (h // f) * f * t.e, t.f)
    lat = np.deg2rad((extent[2] + extent[3]) / 2)
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    aspect = (extent[3] - extent[2]) / ((extent[1] - extent[0]) * np.cos(lat))
    fig = plt.figure(figsize=(width_in, width_in / 3 * aspect + 1.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.16])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    land = (region.mask == LAND_CODE) & (region.dem < rx.WALL_M)
    ref = np.isfinite(reference.sea_distance) & water
    low, one, two = (np.isfinite(variants[v].sea_distance) & water for v in VARIANTS)
    cat = np.full(water.shape, np.nan)
    cat[water & (part.owner >= 0)] = 0  # rooted nowhere
    cat[ref & low] = 1
    cat[ref & one & ~low] = 2
    cat[ref & two & ~one] = 3
    cat[ref & ~two] = 4
    for ax in axes:
        ax.imshow(_category_max(np.where(land, 0.0, np.nan), f), extent=extent,
                  cmap=ListedColormap([LAND_COLOR]), interpolation="nearest", zorder=0)
    axes[0].imshow(_category_max(cat, f), extent=extent, interpolation="nearest", zorder=1, vmin=-0.5, vmax=4.5,
                   cmap=ListedColormap(["#9e9e9e", AGREE_COLOR, A_ONLY_COLOR, SECOND_ROUND_COLOR, B_ONLY_COLOR]))
    for ax, diff in ((axes[1], variants["two_rounds"].ground - variants["one_round"].ground),
                     (axes[2], variants["two_rounds"].ground - reference.ground)):
        im = ax.imshow(_signed_extreme(np.where(water & (np.abs(np.nan_to_num(diff)) > 0.01), diff, np.nan), f),
                       extent=extent, cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest", zorder=1)
    fig.colorbar(im, cax=fig.add_subplot(grid[1, 1:]), orientation="horizontal",
                 label="Lake/river ground difference (m)", extend="both")
    for ax in axes:
        for r0, r1, c0, c1 in part.windows:
            x0, x1 = t.c + c0 * t.a, t.c + c1 * t.a
            y1, y0 = t.f + r0 * t.e, t.f + r1 * t.e
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", linewidth=0.4, zorder=2)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect(1 / np.cos(lat))
        ax.set_xticks(np.arange(np.ceil(extent[0] / 2) * 2, extent[1], 2))
        ax.set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    panel_letters(axes[0], "a", label="Reaching the sea")
    panel_letters(axes[1], "b", label="Minus one round")
    panel_letters(axes[2], "c", label="Minus one domain")
    legend_ax = fig.add_subplot(grid[1, 0])
    legend_ax.axis("off")
    legend_ax.legend(handles=[Patch(color=AGREE_COLOR, label="one domain and lower only"),
                              Patch(color=A_ONLY_COLOR, label="one domain, from one round"),
                              Patch(color=SECOND_ROUND_COLOR, label="one domain, from two rounds"),
                              Patch(color=B_ONLY_COLOR, label="one domain only"),
                              Patch(color="#9e9e9e", label="nowhere")],
                     loc="center", ncols=1, frameon=False, fontsize=6)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        f"Quick-look ({stamp}): {name.replace('_', ' ')}, lake/river surfaces built tile by tile, with channels "
        "entering from lower partners only, and also from same-hop partners in one and in two rounds (production), "
        "against the region's one-domain surface.",
        "(a) Lake/river cells with a water path to the sea in the one-domain surface: also in every tile variant "
        "(green), from the first same-hop round (blue), from the second (orange), in the one domain only (red); "
        "nowhere (grey). (b) Ground after two rounds minus after one; (c) minus the one-domain surface; changes over "
        "1 cm, largest per block. Black: tiles. Land grey. Lon/lat axes.",
    ])


def plot_floods(name: str, scenario: str, region: rx.Region, part: rx.Partition, level: dict[str, np.ndarray],
                reference: np.ndarray, land: np.ndarray, out: Path, stamp: str) -> None:
    """Draw each variant's flooded land against the one-domain solve (quick-look)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from figure_style import (A_ONLY_COLOR, AGREE_COLOR, B_ONLY_COLOR, DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH,
                              apply_style, panel_letters, save_figure, write_caption)

    apply_style()
    h, w = part.owner.shape
    f = max(1, max(h, w) // 900)
    t = region.transform
    extent = (t.c, t.c + (w // f) * f * t.a, t.f + (h // f) * f * t.e, t.f)
    lat = np.deg2rad((extent[2] + extent[3]) / 2)
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    aspect = (extent[3] - extent[2]) / ((extent[1] - extent[0]) * np.cos(lat))
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(width_in, width_in / len(VARIANTS) * aspect + 1.0),
                             layout="constrained")
    ref_wet = (reference > region.dem) & land
    for ax, variant, letter in zip(axes, VARIANTS, "abc"):
        wet = (level[variant] > region.dem) & land
        cat = np.full(wet.shape, np.nan)
        cat[wet & ref_wet], cat[ref_wet & ~wet], cat[wet & ~ref_wet] = 0, 1, 2
        ax.imshow(_category_max(np.where(land, 0.0, np.nan), f), extent=extent, cmap=ListedColormap([LAND_COLOR]),
                  interpolation="nearest", zorder=0)
        ax.imshow(_category_max(cat, f), extent=extent, cmap=ListedColormap([AGREE_COLOR, A_ONLY_COLOR, B_ONLY_COLOR]),
                  vmin=-0.5, vmax=2.5, interpolation="nearest", zorder=1)
        for r0, r1, c0, c1 in part.windows:
            x0, x1 = t.c + c0 * t.a, t.c + c1 * t.a
            y1, y0 = t.f + r0 * t.e, t.f + r1 * t.e
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", linewidth=0.4, zorder=2)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect(1 / np.cos(lat))
        ax.set_xlabel("Longitude (deg)")
        panel_letters(ax, letter, label=VARIANT_LABELS[variant])
    axes[0].set_ylabel("Latitude (deg)")
    fig.legend(handles=[Patch(color=AGREE_COLOR, label="wet in both"),
                        Patch(color=A_ONLY_COLOR, label="wet in one domain only"),
                        Patch(color=B_ONLY_COLOR, label="wet in the tiles only")],
               loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        f"Quick-look ({stamp}): {name.replace('_', ' ')} {scenario}, flooded land of the tiles solved with one "
        "update per hop layer on lake/river surfaces built tile by tile, against the region solved as one domain "
        "on its one-domain surface.",
        "(a) Channels entering from lower partners only; (b) also from same-hop partners in one round; (c) in two "
        "rounds (production). Land wet in both (green), in the one-domain solve only (blue), in the tiles only (red), "
        "largest class per block. Black: tiles. Land grey. Lon/lat axes.",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, required=True, help="tile grid without overlaps (GeoPackage)")
    parser.add_argument("--current-grid", type=Path, required=True, help="the grid --tile-inputs-dir was built for")
    parser.add_argument("--tile-inputs-dir", type=Path, required=True, help="<dir>/<tile_id>/inputs/{dem,mask,...}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=rx._REPO / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--regions", nargs="*", default=["bangladesh"], choices=list(rx.REGIONS))
    parser.add_argument("--scenarios", nargs="*", default=list(rx.SCENARIOS))
    parser.add_argument("--res-arcsec", type=int, default=3)
    parser.add_argument("--tol-m", type=float, default=0.01, help="exchange tolerance (TODO #78 D4)")
    args = parser.parse_args()

    config = load_config(args.config)
    flooding = config["simulation"]["flooding"]
    k, idw_power = int(flooding["knn"]), float(flooding["idw_power"])
    stations = msl_stations(static_level_inputs(config))
    grid, current = gpd.read_file(args.grid), gpd.read_file(args.current_grid)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"run_surface_exchange_test.py {rx._git_hash()}"
    surface_table, flood_table = [], []
    for name in args.regions:
        t0 = time.time()
        region, part, read, settings = rx.build_region(name, grid, current, args.tile_inputs_dir, config,
                                                       args.res_arcsec)
        lr_settings = surface_settings(config, args.res_arcsec)
        msl_m = local_msl_grid(region.dem.shape, region.transform, *stations, k=k, idw_power=idw_power, crs=rx.CRS)
        ground, distance, _ = lake_river_surface(np.where(region.dem < rx.WALL_M, region.dem, np.nan), region.mask,
                                                 msl_m, region.cell_dx_m, region.cell_dy_m, **lr_settings)
        reference = Surfaces(ground, distance, 0, 0)
        tiles_dir = args.out_dir / name / "tiles"
        for t, window in enumerate(part.windows):
            write_tile_inputs(region, window, tiles_dir / str(part.tile_ids[t]))
        variants = {v: tile_surfaces(part, v, tiles_dir, stations, k, idw_power, lr_settings, config["raster_format"])
                    for v in VARIANTS}
        reachable = (part.owner >= 0) & (part.hop[np.maximum(part.owner, 0)] >= 0)
        water = lake_river_cells(region.mask) & reachable
        cell_km2 = region.cell_dx_m * region.cell_dy_m / 1e6
        print(f"{name}: {len(part.tile_ids)} tiles (hops {np.bincount(part.hop[part.hop >= 0]).tolist()}), "
              f"{region.dem.shape[0]} x {region.dem.shape[1]} cells, surfaces in {time.time() - t0:.0f} s", flush=True)
        surface_table += surface_rows(name, part, water, reference, variants, cell_km2)
        with pd.option_context("display.width", 220, "display.float_format", "{:,.3f}".format):
            print(pd.DataFrame(surface_table[-len(VARIANTS) * (len(set(part.hop[part.hop >= 0].tolist())) + 1):]).drop(
                columns="region").to_string(index=False), flush=True)
        plot_surfaces(name, region, part, water, reference, variants, args.out_dir / f"surfaces_{name}.png", stamp)

        land = (region.mask == LAND_CODE) & (region.dem < rx.WALL_M) & reachable
        for scenario in args.scenarios:
            t0 = time.time()
            forcing = rx.scenario_forcing(scenario, read, args.tile_inputs_dir, region, config, settings)
            one_domain = rx.solve_window(region, forcing, settings, (0, region.dem.shape[0], 0, region.dem.shape[1]))
            level = {}
            for v, s in variants.items():
                tiled = dataclasses.replace(region, water_surface=water_surface(
                    msl_m, region.mask, np.where(np.isfinite(s.ground), s.ground, reference.ground)))
                level[v] = rx.run_variants(tiled, forcing, settings, part, args.tol_m)[0]["one_update"]
            flood_table += flood_rows(name, scenario, level, one_domain, region, land, cell_km2)
            with pd.option_context("display.width", 220, "display.float_format", "{:,.3f}".format):
                print(pd.DataFrame(flood_table[-len(VARIANTS):]).drop(columns="region").to_string(index=False),
                      f"({time.time() - t0:.0f} s)", flush=True)
            plot_floods(name, scenario, region, part, level, one_domain, land,
                        args.out_dir / f"floods_{name}_{scenario}.png", stamp)
    pd.DataFrame(surface_table).to_csv(args.out_dir / "surface_metrics.csv", index=False)
    pd.DataFrame(flood_table).to_csv(args.out_dir / "flood_metrics.csv", index=False)
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
