"""Test water-level exchange across tile sides against a one-domain solve; entry point `main()`.

The tiles of the grid without overlaps (--grid) that touch a region's bounds are windows of one set of
inputs: the current grid's per-tile rasters and stations (--tile-inputs-dir, read only), sampled at the
centre pixel of every --res-arcsec cell; land outside the tiles is walled off. Compared on the tiles'
cells: the region solved as one domain (the reference), the tiles without exchange between equal-hop
neighbours, with one update per hop layer (TODO #78 D8), and updated until no shared side changes.
All solves share the region's cell size, lake/river surface and stations, so the tiles differ from the
reference only by being solved apart. Writes exchange_metrics.csv and quick-look maps to --out-dir.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import box

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from boundaries import msl_stations, static_level_inputs, static_station_levels  # noqa: E402
from config_utils import load_config  # noqa: E402
from flood_model import (  # noqa: E402
    coastline_mask, effective_dem, flood_depth_dense, local_msl_grid, static_level_grid,
)
from lake_river_surface import LAND_CODE, MASK_NODATA_CODE, OCEAN_CODE, lake_river_surface, water_surface  # noqa: E402
from rasters import (  # noqa: E402
    WATERLEVEL_NODATA_INT16, decode_dem_cm, decode_friction_int16, decode_waterlevel_cm, grid_spacing_m,
)

REGIONS = {  # lon/lat bounds; the tiles touching them make up the region
    "bangladesh": (88.0, 21.3, 92.0, 25.0),
    "mekong": (104.3, 8.5, 107.2, 11.3),
    "chao_phraya": (99.5, 12.5, 101.5, 15.0),
}
SCENARIOS = ("RP100_SLR_0", "RP1000_SLR_1000")
VARIANTS = ("no_exchange", "one_update", "converged")
NATIVE_ARCSEC = 1  # cell of the per-tile rasters
WALL_M = 9999.0  # ground of land outside the tiles: no water reaches it
CRS = rasterio.crs.CRS.from_epsg(4326)
PX_SETTINGS = ("bank_search_px",)  # lake/river settings counted in cells, scaled to the coarse cell


@dataclass
class Region:
    dem: np.ndarray  # m (DEM datum), float32; WALL_M on walled land
    mask: np.ndarray  # DeltaDTM codes, uint8
    friction: np.ndarray  # m of water level per m of path, float32
    water_surface: np.ndarray  # m, the ground of non-land cells
    transform: Affine
    cell_dx_m: float
    cell_dy_m: float


@dataclass
class Forcing:
    variable: str
    stations: gpd.GeoDataFrame  # levels (m) in column `variable`
    static_level: np.ndarray | None  # m, region grid; None without two-component SLR propagation


@dataclass
class Partition:
    tile_ids: list[int]
    windows: list[tuple[int, int, int, int]]  # (r0, r1, c0, c1), half-open, region cells
    owner: np.ndarray  # tile index per region cell, -1 outside the tiles
    hop: np.ndarray  # BFS steps over shared sides from tiles with a coastline, -1 unreachable
    partners: list[set[int]]  # tiles of the same component sharing a side
    halo: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]  # outside (r, c), inside (r, c) per side cell


def region_lattice(bounds: tuple[float, float, float, float], res_arcsec: int) -> tuple[Affine, tuple[int, int]]:
    """Return the transform and shape of the `res_arcsec` lattice cells covering `bounds` (lon/lat)."""
    per_deg = 3600 / res_arcsec
    ix0, iy0 = int(np.floor(bounds[0] * per_deg + 1e-6)), int(np.floor(bounds[1] * per_deg + 1e-6))
    ix1, iy1 = int(np.ceil(bounds[2] * per_deg - 1e-6)), int(np.ceil(bounds[3] * per_deg - 1e-6))
    res = 1.0 / per_deg
    return Affine(res, 0.0, ix0 * res, 0.0, -res, iy1 * res), (iy1 - iy0, ix1 - ix0)


def partition(tiles: gpd.GeoDataFrame, transform: Affine, shape: tuple[int, int], mask: np.ndarray) -> Partition:
    """Lay the tiles on the region cells and find their sides, partners and hop distances.

    A tile with no cell after snapping its edges to the lattice is left out; snapping two tiles that
    share an edge gives them the same cell boundary, so the windows do not overlap.
    """
    res = transform.a
    owner = np.full(shape, -1, dtype=np.int32)
    ids, windows, components = [], [], []
    for tile in tiles.sort_values("tile_id").itertuples():
        x0, y0, x1, y1 = tile.geometry.bounds
        c0, c1 = round((x0 - transform.c) / res), round((x1 - transform.c) / res)
        r0, r1 = round((transform.f - y1) / res), round((transform.f - y0) / res)
        r0, r1, c0, c1 = max(r0, 0), min(r1, shape[0]), max(c0, 0), min(c1, shape[1])
        if r1 <= r0 or c1 <= c0:
            continue
        if (owner[r0:r1, c0:c1] >= 0).any():
            raise ValueError(f"tile {tile.tile_id} overlaps another tile on the lattice")
        owner[r0:r1, c0:c1] = len(ids)
        ids.append(int(tile.tile_id))
        windows.append((r0, r1, c0, c1))
        components.append(int(tile.component_id))

    halo, partners = [], []
    for k, (r0, r1, c0, c1) in enumerate(windows):
        out_r, out_c, in_r, in_c = [], [], [], []
        cols, rows = np.arange(c0, c1), np.arange(r0, r1)
        for edge, inside, along, axis in ((r0 - 1, r0, cols, 0), (r1, r1 - 1, cols, 0),
                                          (c0 - 1, c0, rows, 1), (c1, c1 - 1, rows, 1)):
            limit = shape[0] if axis == 0 else shape[1]
            if not 0 <= edge < limit:
                continue
            across, inner = np.full(along.size, edge), np.full(along.size, inside)
            out_r.append(across if axis == 0 else along)
            out_c.append(along if axis == 0 else across)
            in_r.append(inner if axis == 0 else along)
            in_c.append(along if axis == 0 else inner)
        cells = tuple(np.concatenate(a) if a else np.zeros(0, dtype=int) for a in (out_r, out_c, in_r, in_c))
        neighbour = owner[cells[0], cells[1]]
        keep = neighbour >= 0
        halo.append(tuple(a[keep] for a in cells))
        partners.append({int(n) for n in np.unique(neighbour[keep]) if components[n] == components[k]})

    hop = np.full(len(ids), -1, dtype=np.int32)
    frontier = [k for k, (r0, r1, c0, c1) in enumerate(windows) if coastline_mask(mask[r0:r1, c0:c1], OCEAN_CODE).any()]
    hop[frontier] = 0
    while frontier:
        nxt = sorted({n for k in frontier for n in partners[k] if hop[n] < 0})
        for n in nxt:
            hop[n] = hop[frontier[0]] + 1
        frontier = nxt
    return Partition(ids, windows, owner, hop, partners, halo)


def sample_tile_inputs(tile_ids: list[int], inputs_dir: Path, transform: Affine, shape: tuple[int, int],
                       friction_scale_factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return DEM (m), mask and friction (m/m) at the centre pixel of each cell; NaN / 255 where no tile has it.

    The tiles' rasters share one 1 arcsecond lattice; where tiles overlap the lowest tile_id is taken.
    """
    dem = np.full(shape, np.nan, dtype=np.float32)
    mask = np.full(shape, MASK_NODATA_CODE, dtype=np.uint8)
    friction = np.full(shape, np.nan, dtype=np.float32)
    xc = transform.c + (np.arange(shape[1]) + 0.5) * transform.a
    yc = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
    for tile_id in sorted(tile_ids):
        folder = inputs_dir / str(tile_id) / "inputs"
        with rasterio.open(folder / "dem.tif") as d, rasterio.open(folder / "mask.tif") as m, \
                rasterio.open(folder / "friction.tif") as f:
            if not (d.transform == m.transform == f.transform and d.shape == m.shape == f.shape):
                raise ValueError(f"{folder}: dem, mask and friction are not on one grid")
            b, st = d.bounds, d.transform
            cols = np.flatnonzero((xc > b.left) & (xc < b.right))
            rows = np.flatnonzero((yc > b.bottom) & (yc < b.top))
            if not cols.size or not rows.size or not np.isnan(dem[np.ix_(rows, cols)]).any():
                continue
            src_c = np.clip(np.floor((xc[cols] - st.c) / st.a).astype(int), 0, d.width - 1)
            src_r = np.clip(np.floor((yc[rows] - st.f) / st.e).astype(int), 0, d.height - 1)
            for part in np.array_split(np.arange(rows.size), max(1, rows.size // 800)):
                rr = src_r[part]
                window = Window(int(src_c.min()), int(rr.min()), int(src_c.max() - src_c.min() + 1),
                                int(rr.max() - rr.min() + 1))
                pick = np.ix_(rr - rr.min(), src_c - src_c.min())
                raw_dem = d.read(1, window=window)[pick]
                raw_mask = m.read(1, window=window)[pick]
                raw_friction = f.read(1, window=window)[pick]
                block = np.ix_(rows[part], cols)
                sub_dem, sub_mask, sub_friction = dem[block], mask[block], friction[block]
                fill = np.isnan(sub_dem) & (raw_dem != d.nodata)
                sub_dem[fill] = decode_dem_cm(raw_dem[fill])
                has_mask = fill & (raw_mask != m.nodata)
                sub_mask[has_mask] = raw_mask[has_mask].astype(np.uint8)
                has_friction = fill & (raw_friction != f.nodata)
                sub_friction[has_friction] = decode_friction_int16(raw_friction[has_friction]) * np.float32(
                    friction_scale_factor)
                dem[block], mask[block], friction[block] = sub_dem, sub_mask, sub_friction
    return dem, mask, friction


def wall_off(dem: np.ndarray, mask: np.ndarray, friction: np.ndarray, owner: np.ndarray) -> int:
    """Wall off land outside the tiles and cells no tile input covers; the sea stays sea. Return walled tile cells."""
    no_input = np.isnan(dem) | (mask == MASK_NODATA_CODE)
    outside = (owner < 0) & (mask != OCEAN_CODE)
    wall = outside | no_input
    dem[wall], mask[wall], friction[wall] = WALL_M, LAND_CODE, 1.0
    friction[np.isnan(friction)] = 1.0
    return int((no_input & (owner >= 0)).sum())


def solve_window(region: Region, forcing: Forcing, settings: dict, window: tuple[int, int, int, int], *,
                 seeds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                 wall: np.ndarray | None = None) -> np.ndarray:
    """Return the water level (m, -inf where dry) on `window`, from the coast or from `seeds`.

    `seeds` (rows, cols, levels) in window cells replace the coastal forcing; `wall` (window shape)
    marks cells walled off for this solve.
    """
    r0, r1, c0, c1 = window
    sl = (slice(r0, r1), slice(c0, c1))
    dem, mask = region.dem[sl], region.mask[sl]
    if wall is not None:
        dem, mask = dem.copy(), mask.copy()
        dem[wall], mask[wall] = WALL_M, LAND_CODE
    surface_m = region.water_surface[sl]
    forcing_kwargs = {"boundaries": forcing.stations} if seeds is None else dict(
        zip(("seed_rows", "seed_cols", "seed_values"), seeds))
    depth, _ = flood_depth_dense(
        dem, mask, region.friction[sl], region.transform * Affine.translation(c0, r0),
        cell_dx_m=region.cell_dx_m, cell_dy_m=region.cell_dy_m, k=settings["k"], idw_power=settings["idw_power"],
        variable=forcing.variable, ocean_code=OCEAN_CODE, waterlevel_epsilon_m=settings["waterlevel_epsilon_m"],
        static_level=None if forcing.static_level is None else forcing.static_level[sl],
        water_friction_m_per_m=settings["water_friction_m_per_m"], model="eikonal", crs=CRS,
        water_surface_m=surface_m, **forcing_kwargs)
    return np.where(depth > 0, effective_dem(dem, mask, surface_m) + depth, -np.inf).astype(np.float32)


def side_seeds(part: Partition, tile: int, sources: set[int], level: np.ndarray, tol_m: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the wet side cells of `sources` next to `tile` that stand over its own level by more than `tol_m`."""
    out_r, out_c, in_r, in_c = part.halo[tile]
    take = np.isin(part.owner[out_r, out_c], list(sources))
    out_r, out_c, in_r, in_c = out_r[take], out_c[take], in_r[take], in_c[take]
    lv = level[out_r, out_c]
    keep = np.isfinite(lv) & (lv > level[in_r, in_c] + tol_m)
    return out_r[keep], out_c[keep], lv[keep]


def seeded_solve(region: Region, forcing: Forcing, settings: dict, part: Partition, tile: int,
                 seeds: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Solve `tile` from side seeds on its window plus a one-cell halo; return the level on its window."""
    r0, r1, c0, c1 = part.windows[tile]
    shape = part.owner.shape
    e0, e1, f0, f1 = max(r0 - 1, 0), min(r1 + 1, shape[0]), max(c0 - 1, 0), min(c1 + 1, shape[1])
    rows, cols, values = seeds[0] - e0, seeds[1] - f0, seeds[2]
    wall = (part.owner[e0:e1, f0:f1] != tile) & (region.mask[e0:e1, f0:f1] != OCEAN_CODE)
    wall[rows, cols] = False
    level = solve_window(region, forcing, settings, (e0, e1, f0, f1), seeds=(rows, cols, values), wall=wall)
    return level[r0 - e0:r1 - e0, c0 - f0:c1 - f0]


def run_variants(region: Region, forcing: Forcing, settings: dict, part: Partition, tol_m: float,
                 max_rounds: int = 50) -> tuple[dict[str, np.ndarray], dict]:
    """Return the level (m, -inf dry) of every variant and its counts (solves, updates, rounds, residual).

    no_exchange: hop 0 from its coast, then hop r from its hop r-1 partners. one_update: as no_exchange,
    each layer then updated once from its equal-hop partners (all from the layer's levels before the
    update), before the next layer reads it. converged: one_update, then every tile updated from all
    partners until no side stands higher than the tile by more than `tol_m`.
    """
    hops = sorted(set(part.hop[part.hop >= 0].tolist()))
    layer = {h: [k for k in range(len(part.tile_ids)) if part.hop[k] == h] for h in hops}
    coast = np.full(part.owner.shape, -np.inf, dtype=np.float32)
    for k in layer.get(0, []):
        r0, r1, c0, c1 = part.windows[k]
        coast[r0:r1, c0:c1] = solve_window(region, forcing, settings, part.windows[k])

    def first_solves(level: np.ndarray, h: int, stats: dict) -> None:
        for k in layer[h]:
            seeds = side_seeds(part, k, {n for n in part.partners[k] if part.hop[n] == h - 1}, level, tol_m)
            if seeds[0].size:
                r0, r1, c0, c1 = part.windows[k]
                level[r0:r1, c0:c1] = seeded_solve(region, forcing, settings, part, k, seeds)
                stats["solves"] += 1

    def update(level: np.ndarray, tiles: list[int], sources_of, stats: dict) -> int:
        # A side cell stands a step's attenuation above the cell it seeds, so seeds alone do not show
        # whether an update changes anything: an update counts where it raises a level by over tol_m.
        frozen = level.copy()
        updated = 0
        for k in tiles:
            seeds = side_seeds(part, k, sources_of(k), frozen, tol_m)
            if not seeds[0].size:
                continue
            r0, r1, c0, c1 = part.windows[k]
            old = level[r0:r1, c0:c1]
            new = np.maximum(old, seeded_solve(region, forcing, settings, part, k, seeds))
            stats["update_solves"] += 1
            if (np.isfinite(new) & (new > old + tol_m)).any():
                level[r0:r1, c0:c1] = new
                updated += 1
        stats["updates"] += updated
        return updated

    results, counts = {}, {}
    stats = {"solves": len(layer.get(0, [])), "update_solves": 0, "updates": 0}
    level = coast.copy()
    for h in hops[1:]:
        first_solves(level, h, stats)
    results["no_exchange"], counts["no_exchange"] = level, dict(stats)

    stats = {"solves": len(layer.get(0, [])), "update_solves": 0, "updates": 0}
    level = coast.copy()
    for h in hops:
        if h > 0:
            first_solves(level, h, stats)
        update(level, layer[h], lambda k, h=h: {n for n in part.partners[k] if part.hop[n] == h}, stats)
    results["one_update"], counts["one_update"] = level, dict(stats)

    reachable = [k for k in range(len(part.tile_ids)) if part.hop[k] >= 0]
    stats = dict(counts["one_update"], rounds=0)
    level = level.copy()
    while stats["rounds"] < max_rounds:
        n = update(level, reachable, lambda k: part.partners[k], stats)
        if stats["rounds"] == 0:
            counts["one_update"]["residual_tiles"] = n  # tiles a second update would raise
        if not n:
            break
        stats["rounds"] += 1
    stats["capped"] = stats["rounds"] >= max_rounds
    results["converged"], counts["converged"] = level, stats
    return results, counts


def compare(level: np.ndarray, reference: np.ndarray, surface: np.ndarray, valid: np.ndarray, cell_km2: float,
            side_km: np.ndarray) -> dict:
    """Return wet-area agreement and level differences of `level` against `reference` on `valid` cells."""
    wet, ref = (level > surface) & valid, (reference > surface) & valid
    hits, miss, extra = wet & ref, ref & ~wet, wet & ~ref
    diff = np.abs(level[hits] - reference[hits]) if hits.any() else np.zeros(1)
    n = int(hits.sum() + miss.sum() + extra.sum())
    return {
        "wet_ref_km2": ref.sum() * cell_km2, "wet_km2": wet.sum() * cell_km2,
        "miss_km2": miss.sum() * cell_km2, "extra_km2": extra.sum() * cell_km2,
        "csi": hits.sum() / n if n else 1.0,
        "dlevel_mean_m": float(diff.mean()), "dlevel_p95_m": float(np.percentile(diff, 95)),
        "dlevel_max_m": float(diff.max()),
        "miss_within_2km_of_side": float((miss & (side_km <= 2.0)).sum() / miss.sum()) if miss.any() else np.nan,
    }


def wet_sides(part: Partition, level: np.ndarray, surface: np.ndarray) -> int:
    """Count partner pairs with at least one side cell wet on both sides."""
    wet = level > surface
    pairs = set()
    for k, (out_r, out_c, in_r, in_c) in enumerate(part.halo):
        both = wet[out_r, out_c] & wet[in_r, in_c]
        for n in np.unique(part.owner[out_r[both], out_c[both]]):
            if int(n) in part.partners[k]:
                pairs.add(tuple(sorted((k, int(n)))))
    return len(pairs)


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def plot_variants(name: str, region: Region, part: Partition, reference: np.ndarray, results: dict[str, np.ndarray],
                  surface: np.ndarray, valid: np.ndarray, out: Path, stamp: str) -> None:
    """Draw the reference depth and two variants' agreement with it (quick-look)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from figure_style import (A_ONLY_COLOR, AGREE_COLOR, B_ONLY_COLOR, DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH,
                              apply_style, panel_letters, save_figure, write_caption)

    apply_style()
    h, w = part.owner.shape
    step = max(1, max(h, w) // 1500)
    t = region.transform
    extent = (t.c, t.c + w * t.a, t.f + h * t.e, t.f)
    lat = np.deg2rad((extent[2] + extent[3]) / 2)
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    aspect = (extent[3] - extent[2]) / ((extent[1] - extent[0]) * np.cos(lat))
    fig, axes = plt.subplots(1, 3, figsize=(width_in, width_in / 3 * aspect + 1.0), layout="constrained")
    land = (region.mask == LAND_CODE) & (region.dem < WALL_M)
    ref_wet = (reference > surface) & valid
    depth = np.where(ref_wet, reference - surface, np.nan)
    for ax in axes:
        ax.imshow(np.where(land, 1.0, np.nan)[::step, ::step], extent=extent, cmap=ListedColormap([LAND_COLOR]),
                  interpolation="nearest", zorder=0)
    im = axes[0].imshow(depth[::step, ::step], extent=extent, cmap="Blues", vmin=0, vmax=3, interpolation="nearest",
                        zorder=1)
    fig.colorbar(im, ax=axes[0], orientation="horizontal", label="Depth, one domain (m)", extend="max", shrink=0.8)
    cmap = ListedColormap([AGREE_COLOR, A_ONLY_COLOR, B_ONLY_COLOR])
    for ax, variant in zip(axes[1:], ("one_update", "no_exchange")):
        wet = (results[variant] > surface) & valid
        cls = np.full(wet.shape, np.nan)
        cls[wet & ref_wet], cls[ref_wet & ~wet], cls[wet & ~ref_wet] = 0, 1, 2
        ax.imshow(cls[::step, ::step], extent=extent, cmap=cmap, vmin=-0.5, vmax=2.5, interpolation="nearest", zorder=1)
    for ax in axes:
        for r0, r1, c0, c1 in part.windows:
            x0, x1 = t.c + c0 * t.a, t.c + c1 * t.a
            y1, y0 = t.f + r0 * t.e, t.f + r1 * t.e
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", linewidth=0.4, zorder=2)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect(1 / np.cos(lat))
        ax.set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    panel_letters(axes[0], "a", label="One domain")
    panel_letters(axes[1], "b", label="One update")
    panel_letters(axes[2], "c", label="No exchange")
    fig.legend(handles=[Patch(color=AGREE_COLOR, label="wet in both"),
                        Patch(color=A_ONLY_COLOR, label="wet in one domain only"),
                        Patch(color=B_ONLY_COLOR, label="wet in the tiles only")],
               loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        f"Quick-look ({stamp}): {name.replace('_', ' ')}, the region solved as one domain (a) against its tiles "
        "solved apart with one update per hop layer (b) and without exchange between equal-hop tiles (c).",
        "(a) Depth of the one-domain solve. (b, c) Wet cells in both (green), in the one-domain solve only (blue), "
        "in the tiles only (red). Black: tiles. Land grey. Lon/lat axes.",
    ])


def build_region(name: str, grid: gpd.GeoDataFrame, current: gpd.GeoDataFrame, inputs_dir: Path, config: dict,
                 res_arcsec: int) -> tuple[Region, Partition, list[int], dict]:
    """Return the region's inputs and partition, the current tiles it reads and the solver settings."""
    tiles = grid[grid.intersects(box(*REGIONS[name]))]
    transform, shape = region_lattice(tuple(tiles.total_bounds), res_arcsec)
    h, w = shape
    footprint = (transform.c, transform.f + h * transform.e, transform.c + w * transform.a, transform.f)
    read = sorted(int(t) for t in current.loc[current.intersects(box(*footprint)), "tile_id"])
    flooding = config["simulation"]["flooding"]
    settings = {"k": int(flooding["knn"]), "idw_power": float(flooding["idw_power"]),
                "waterlevel_epsilon_m": float(flooding["waterlevel_epsilon_m"]),
                "water_friction_m_per_m": float(flooding["water_friction"]) * float(flooding["friction_scale_factor"])}
    dem, mask, friction = sample_tile_inputs(read, inputs_dir, transform, shape, float(flooding["friction_scale_factor"]))
    part = partition(tiles, transform, shape, mask)
    n_walled = wall_off(dem, mask, friction, part.owner)
    cell_dx_m, cell_dy_m = grid_spacing_m(transform, CRS, h)
    msl = msl_stations(static_level_inputs(config))
    msl_m = local_msl_grid(shape, transform, *msl, k=settings["k"], idw_power=settings["idw_power"], crs=CRS)
    lr_settings = dict(flooding["lake_river_surface"])
    for key in PX_SETTINGS:
        lr_settings[key] = max(1, round(lr_settings[key] * NATIVE_ARCSEC / res_arcsec))
    lakes, _, _ = lake_river_surface(np.where(dem < WALL_M, dem, np.nan), mask, msl_m, cell_dx_m, cell_dy_m,
                                     **lr_settings)
    region = Region(dem, mask, friction, water_surface(msl_m, mask, lakes), transform, cell_dx_m, cell_dy_m)
    settings["n_walled_tile_cells"] = n_walled
    return region, part, read, settings


def scenario_forcing(scenario: str, read: list[int], inputs_dir: Path, region: Region, config: dict,
                     settings: dict) -> Forcing:
    """Return the stations of the current tiles read (levels in m) and the static level of `scenario`."""
    return_period, waterlevel_name = scenario.split("_", 1)
    paths = [inputs_dir / str(t) / "inputs" / f"boundaries_{scenario}.gpkg" for t in read]
    stations = pd.concat([gpd.read_file(p) for p in paths if p.exists()], ignore_index=True)
    stations = stations.loc[~stations.geometry.apply(lambda p: (round(p.x, 6), round(p.y, 6))).duplicated()]
    levels = stations[waterlevel_name].to_numpy().astype(np.int16)
    has_level = levels != WATERLEVEL_NODATA_INT16
    stations = gpd.GeoDataFrame({waterlevel_name: decode_waterlevel_cm(levels[has_level])},
                                geometry=stations.geometry.to_numpy()[has_level], crs=stations.crs)
    static = None
    if config["simulation"]["flooding"]["slr_propagation"] == "two_component":
        static = static_level_grid(region.dem.shape, region.transform,
                                   *static_station_levels(**static_level_inputs(config), return_period=return_period,
                                                          waterlevel_name=waterlevel_name),
                                   k=settings["k"], idw_power=settings["idw_power"], crs=CRS)
    return Forcing(waterlevel_name, stations, static)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, required=True, help="tile grid without overlaps (GeoPackage)")
    parser.add_argument("--current-grid", type=Path, required=True, help="the grid --tile-inputs-dir was built for")
    parser.add_argument("--tile-inputs-dir", type=Path, required=True, help="<dir>/<tile_id>/inputs/{dem,mask,...}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=_REPO / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--regions", nargs="*", default=list(REGIONS), choices=list(REGIONS))
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--res-arcsec", type=int, default=3)
    parser.add_argument("--tol-m", type=float, default=0.01, help="exchange tolerance (TODO #78 D4)")
    parser.add_argument("--slr-propagation", choices=("two_component", "attenuated"), default=None,
                        help="replace simulation.flooding.slr_propagation")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.slr_propagation is not None:
        config["simulation"]["flooding"]["slr_propagation"] = args.slr_propagation
    grid, current = gpd.read_file(args.grid), gpd.read_file(args.current_grid)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"run_exchange_test.py {_git_hash()}"
    rows = []
    for name in args.regions:
        t0 = time.time()
        region, part, read, settings = build_region(name, grid, current, args.tile_inputs_dir, config, args.res_arcsec)
        print(f"{name}: {len(part.tile_ids)} tiles (hops {np.bincount(part.hop[part.hop >= 0]).tolist()}, "
              f"unreachable {int((part.hop < 0).sum())}), {region.dem.shape[0]} x {region.dem.shape[1]} cells, "
              f"{len(read)} current tiles read, {settings['n_walled_tile_cells']} tile cells without input, "
              f"{time.time() - t0:.0f} s", flush=True)
        surface = effective_dem(region.dem, region.mask, region.water_surface)
        coast_tiles = sum(int(coastline_mask(region.mask[r0:r1, c0:c1], OCEAN_CODE).sum())
                          for r0, r1, c0, c1 in part.windows)
        print(f"  coastline cells: region {int(coastline_mask(region.mask, OCEAN_CODE).sum())}, "
              f"tiles {coast_tiles}", flush=True)
        valid = (part.owner >= 0) & (region.mask != OCEAN_CODE) & (region.dem < WALL_M)
        sides = np.zeros(part.owner.shape, dtype=bool)
        for out_r, out_c, _, _ in part.halo:
            sides[out_r, out_c] = True
        side_km = ndimage.distance_transform_edt(~sides, sampling=(region.cell_dy_m / 1000, region.cell_dx_m / 1000))
        cell_km2 = region.cell_dx_m * region.cell_dy_m / 1e6
        for scenario in args.scenarios:
            t0 = time.time()
            forcing = scenario_forcing(scenario, read, args.tile_inputs_dir, region, config, settings)
            reference = solve_window(region, forcing, settings, (0, region.dem.shape[0], 0, region.dem.shape[1]))
            t_ref = time.time() - t0
            t0 = time.time()
            results, counts = run_variants(region, forcing, settings, part, args.tol_m)
            t_tiles = time.time() - t0
            for variant in VARIANTS:
                rows.append({"region": name, "scenario": scenario, "variant": variant, "tiles": len(part.tile_ids),
                             "wet_sides": wet_sides(part, results[variant], surface),
                             "wet_sides_ref": wet_sides(part, reference, surface),
                             **counts[variant], **compare(results[variant], reference, surface, valid, cell_km2,
                                                          side_km),
                             "time_ref_s": t_ref, "time_tiles_s": t_tiles})
            table = pd.DataFrame(rows[-len(VARIANTS):])
            with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
                print(table[["scenario", "variant", "solves", "update_solves", "updates", "wet_ref_km2", "miss_km2", "extra_km2", "csi",
                             "dlevel_p95_m", "dlevel_max_m"]].to_string(index=False), flush=True)
            plot_variants(name, region, part, reference, results, surface, valid,
                          args.out_dir / f"exchange_{name}_{scenario}.png", stamp)
    pd.DataFrame(rows).to_csv(args.out_dir / "exchange_metrics.csv", index=False)
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
