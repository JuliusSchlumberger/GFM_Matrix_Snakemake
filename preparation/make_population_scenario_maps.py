"""Write SSP population scenario maps: WorldPop 2020 counts x per-country SSP growth factors.

Scenarios: population_growth.ssps x output_years; a year past the projections gives one map per
visualization.extended_pathways.variants continuation (assumptions, not projections).

Run: python preparation/make_population_scenario_maps.py --config <config.yml> --out-dir <dir> [--quicklook]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import hydromt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, load_data_catalog  # noqa: E402
from population_extension import extend_growth_factors  # noqa: E402
from population_growth import load_ssp_growth_factors  # noqa: E402

logger = logging.getLogger("population_scenarios")

POPULATION = "population"
GROWTH_TABLE = "ssp_population_growth_factors"
GEOGUNITS = "geogunit_protection_units"
ISO_TABLE = "flopros_protection_standards"

NODATA = -99999.0
GEOGUNIT_INVALID = -1
TILE = 512
BAND_ROWS = TILE  # one output tile row per band, so every compressed tile is written once


def growth_factors_at(growth_df: pd.DataFrame, ssp: str, year: int) -> dict[str, float]:
    """Interpolate every country's factor linearly to `year`; years off the table are clamped."""
    table = growth_df.xs(ssp, level="scenario")
    years = np.asarray(table.columns, dtype=float)
    return {iso: float(np.interp(year, years, row)) for iso, row in zip(table.index, table.to_numpy(dtype=float))}


def geogunit_factors(iso_by_geogunit: dict[int, str], factor_by_iso: dict[str, float]) -> np.ndarray:
    """Return an array indexed by geogunit ID holding its country's factor (1.0 if unknown)."""
    factors = np.ones(max(iso_by_geogunit) + 1, dtype="float64")
    for gid, iso in iso_by_geogunit.items():
        if gid >= 0:
            factors[gid] = factor_by_iso.get(iso, 1.0)
    return factors


def scenario_factors(
    growth_df: pd.DataFrame, iso_by_geogunit: dict[int, str], ssps: list[str], years: list[int],
    variants: dict[str, dict],
) -> dict[str, np.ndarray]:
    """Map each output name to its per-geogunit factor array.

    Years after the last projected year get one map per `variants` continuation (extend_growth_factors).
    """
    missing = sorted(set(ssps) - set(growth_df.index.get_level_values("scenario")))
    if missing:
        raise ValueError(f"SSPs {missing} are not in the growth table")
    last = max(growth_df.columns)
    extended = {}
    if max(years) > last:
        to_year = -(-max(years) // 5) * 5
        extended = {name: extend_growth_factors(growth_df, spec, to_year) for name, spec in variants.items()}

    out = {}
    for ssp in ssps:
        for year in years:
            if year <= last:
                out[f"population_{ssp}_{year}"] = geogunit_factors(
                    iso_by_geogunit, growth_factors_at(growth_df, ssp, year))
                continue
            for name, table in extended.items():
                out[f"population_{ssp}_{year}_{name}"] = geogunit_factors(
                    iso_by_geogunit, growth_factors_at(table, ssp, year))
    return out


def read_geogunit_ids(catalog: hydromt.DataCatalog, reference: xr.DataArray) -> np.ndarray:
    """Return WRI geogunit_107 IDs on `reference`'s grid (nearest neighbour); -1 where none."""
    da = catalog.get_rasterdataset(GEOGUNITS, bbox=list(reference.raster.bounds), variables=["Geogunits"])
    ids = da.raster.reproject_like(reference, method="nearest").values.squeeze().astype("float64")
    out = np.full(ids.shape, GEOGUNIT_INVALID, dtype="int32")
    known = np.isfinite(ids) & (ids >= 0)  # also drops the -9999 fill
    out[known] = ids[known].astype("int32")
    return out


def scale_population(pop: np.ndarray, valid: np.ndarray, geo_ids: np.ndarray,
                     factor_by_geogunit: np.ndarray) -> np.ndarray:
    """Multiply each valid cell by its geogunit's factor; invalid cells become NODATA.

    Cells without a geogunit, or with one outside `factor_by_geogunit`, keep their count.
    """
    known = valid & (geo_ids >= 0) & (geo_ids < factor_by_geogunit.size)
    factor = np.ones(pop.shape, dtype="float64")
    factor[known] = factor_by_geogunit[geo_ids[known]]
    out = np.full(pop.shape, NODATA, dtype="float32")
    out[valid] = (pop[valid] * factor[valid]).astype("float32")
    return out


def make_maps(catalog: hydromt.DataCatalog, out_dir: Path, ssps: list[str], years: list[int],
              variants: dict[str, dict], bbox: list[float]) -> list[Path]:
    """Write one population-count GeoTIFF per scenario on the WorldPop grid; return the paths.

    A cell's country is its WRI geogunit_107 unit (nearest neighbour) looked up in the
    FLOPROS ISO column; the country's factor scales the cell uniformly. Cells without a
    geogunit, or whose country has no projection, keep the 2020 count.
    """
    growth_df = load_ssp_growth_factors(catalog.get_source(GROWTH_TABLE).path)
    iso_column = catalog.get_dataframe(ISO_TABLE)["ISO"]
    iso_by_geogunit = {int(gid): str(iso) for gid, iso in iso_column.items() if pd.notna(iso)}
    factors = scenario_factors(growth_df, iso_by_geogunit, ssps, years, variants)

    pop_all = catalog.get_rasterdataset(POPULATION, bbox=bbox).squeeze(drop=True)
    src_nodata = pop_all.raster.nodata
    height, width = pop_all.raster.shape
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 1, "dtype": "float32",
        "crs": pop_all.raster.crs, "transform": pop_all.raster.transform, "nodata": NODATA,
        "compress": "lzw", "tiled": True, "blockxsize": TILE, "blockysize": TILE, "BIGTIFF": "IF_SAFER",
    }
    bands = [(row0, min(row0 + BAND_ROWS, height)) for row0 in range(0, height, BAND_ROWS)]
    if len(bands) > 1 and bands[-1][1] - bands[-1][0] < 2:  # hydromt needs >= 2 rows to derive a grid
        bands[-2:] = [(bands[-2][0], height)]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.tif" for name in factors]
    with ExitStack() as stack:
        dsts = [stack.enter_context(rasterio.open(p, "w", **profile)) for p in paths]
        for row0, row1 in bands:
            band = pop_all.isel({pop_all.raster.y_dim: slice(row0, row1)})
            pop = band.values.astype("float64")
            valid = np.isfinite(pop) if src_nodata is None else np.isfinite(pop) & (pop != src_nodata)
            geo_ids = read_geogunit_ids(catalog, band)
            window = Window(0, row0, width, row1 - row0)
            for dst, factor_by_geogunit in zip(dsts, factors.values()):
                dst.write(scale_population(pop, valid, geo_ids, factor_by_geogunit), 1, window=window)
            logger.info("rows %d-%d of %d done", row0, row1, height)
    return paths


def _git_hash() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "no-git"
    return result.stdout.strip()


def plot_quicklook(paths: list[Path], population_path: str | Path, out_png: Path, cells_per_pixel: int = 30) -> None:
    """Map each scenario's ratio to 2020 on a coarse grid (diagnostic, not a deliverable)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    with rasterio.open(paths[0]) as ref:
        bounds = ref.bounds
        shape = (max(1, ref.height // cells_per_pixel), max(1, ref.width // cells_per_pixel))
    with rasterio.open(population_path) as src:
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        base = src.read(1, window=window, out_shape=shape, resampling=Resampling.average, masked=True)

    ncols = min(4, len(paths))
    nrows = -(-len(paths) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.6 * nrows), squeeze=False, constrained_layout=True)
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.5, vmax=2.0)
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    for ax, path in zip(axes.flat, paths):
        with rasterio.open(path) as src:
            scenario = src.read(1, out_shape=shape, resampling=Resampling.average, masked=True)
        image = ax.imshow(scenario / base, extent=extent, cmap="RdBu_r", norm=norm, interpolation="nearest")
        ax.set_title(path.stem, fontsize=8)
    for ax in axes.flat[len(paths):]:
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, extend="both", shrink=0.8, label="Population / 2020 population (-)")
    fig.suptitle(f"population scenario maps, ratio to 2020 | git {_git_hash()}", fontsize=9)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "snakemake_workflow" / "config"
                                                / "config.yml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ssps", nargs="+", default=None, help="default: population_growth.ssps")
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="default: population_growth.output_years; a year after the projections gives one "
                             "map per visualization.extended_pathways.variants continuation")
    parser.add_argument("--bbox", nargs=4, type=float, default=[-180.0, -90.0, 180.0, 90.0],
                        metavar=("W", "S", "E", "N"), help="lon/lat bounds, EPSG:4326 (default: global)")
    parser.add_argument("--quicklook", action="store_true",
                        help="also write quicklook_ratio_to_2020.png for the last year")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    catalog = load_data_catalog(cfg)
    ssps = args.ssps or list(cfg["population_growth"]["ssps"])
    years = sorted(args.years or [int(y) for y in cfg["population_growth"]["output_years"]])
    variants = cfg["visualization"]["extended_pathways"]["variants"]
    paths = make_maps(catalog, args.out_dir, ssps, years, variants, args.bbox)
    logger.info("wrote %d maps to %s", len(paths), args.out_dir)
    if args.quicklook:
        last_year = [p for p in paths if p.stem.split("_")[2] == str(years[-1])]
        plot_quicklook(last_year, catalog.get_source(POPULATION).path, args.out_dir / "quicklook_ratio_to_2020.png")


if __name__ == "__main__":
    main()
