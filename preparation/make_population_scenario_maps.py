"""Write SSP population scenario maps: WorldPop 2020 counts x per-country SSP growth factors.

Run: python make_population_scenario_maps.py --data-root <data_root> --out-dir <dir> [--quicklook]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import warnings
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import hydromt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.windows import Window

logger = logging.getLogger("population_scenarios")

CATALOG = Path(__file__).with_name("data_catalog_excerpt.yml")
POPULATION = "population"
GROWTH_TABLE = "ssp_population_growth_factors"
GEOGUNITS = "geogunit_protection_units"
ISO_TABLE = "flopros_protection_standards"

BASE_YEAR = 2020
NODATA = -99999.0
GEOGUNIT_INVALID = -1
TILE = 512
BAND_ROWS = TILE  # one output tile row per band, so every compressed tile is written once

# Mirror config.yml population_growth.{ssps, output_years} and
# visualization.extended_pathways.variants (assumptions past 2100, not projections).
DEFAULT_SSPS = ["SSP1", "SSP2", "SSP3", "SSP5"]
DEFAULT_YEARS = list(range(2025, 2101, 5))
VARIANTS = {
    "stabilise": {"mode": "constant"},
    "trend": {"mode": "trend", "window": 25, "half_life": 50},
    "decline": {"mode": "rate", "annual": -0.005},
}

# IIASA country names absent from or named differently in Natural Earth lowres.
_NAME_TO_ISO_OVERRIDES = {
    "Antigua and Barbuda": "ATG", "Aruba": "ABW", "Bahrain": "BHR", "Barbados": "BRB",
    "Bosnia and Herzegovina": "BIH", "Brunei Darussalam": "BRN", "Cabo Verde": "CPV",
    "Central African Republic": "CAF", "Comoros": "COM", "Curaçao": "CUW", "Curacao": "CUW",
    "Democratic Republic of the Congo": "COD", "Dominican Republic": "DOM", "Equatorial Guinea": "GNQ",
    "Eswatini": "SWZ", "French Guiana": "GUF", "French Polynesia": "PYF", "Grenada": "GRD",
    "Guadeloupe": "GLP", "Guam": "GUM", "Hong Kong": "HKG", "Kiribati": "KIR", "Macao": "MAC",
    "Maldives": "MDV", "Malta": "MLT", "Martinique": "MTQ", "Mauritius": "MUS", "Mayotte": "MYT",
    "Micronesia": "FSM", "Russian Federation": "RUS", "Réunion": "REU", "Reunion": "REU",
    "Saint Lucia": "LCA", "Saint Vincent and the Grenadines": "VCT", "Samoa": "WSM",
    "Sao Tome and Principe": "STP", "Seychelles": "SYC", "Singapore": "SGP", "Solomon Islands": "SLB",
    "South Sudan": "SSD", "Tonga": "TON", "United States": "USA", "United States Virgin Islands": "VIR",
    "Viet Nam": "VNM", "Vietnam": "VNM", "Western Sahara": "ESH",
}


def name_to_iso() -> dict[str, str]:
    """Map country names to ISO-3: Natural Earth lowres plus the overrides.

    Needs geopandas < 1.0, which still bundles naturalearth_lowres.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    mapping = {
        row["name"].strip(): row["iso_a3"].strip()
        for _, row in world.iterrows()
        if pd.notna(row["iso_a3"]) and str(row["iso_a3"]).strip() not in ("-99", "")
    }
    mapping.update(_NAME_TO_ISO_OVERRIDES)
    return mapping


def load_ssp_growth_factors(
    xlsx_path: str | Path,
    scenario_sheet: str = "SSP_scenarios",
    baseline_sheet: str = "historical_data_SSP",
    base_year: int = BASE_YEAR,
) -> pd.DataFrame:
    """Load growth factors indexed (scenario, ISO) with one column per year.

    factor = population(SSP, country, year) / population(country, base_year), so the
    base year is 1.0. Row 0 of both IAMC sheets is an Excel-table header; the real
    header is row 1. Countries without an ISO-3 match or base-year population are
    dropped with a warning.
    """
    proj = pd.read_excel(xlsx_path, sheet_name=scenario_sheet, header=1)
    hist = pd.read_excel(xlsx_path, sheet_name=baseline_sheet, header=1)

    year_cols = sorted(int(c) for c in proj.columns
                       if isinstance(c, (int, float)) and c > base_year and proj[c].notna().any())
    base_pop = hist.drop_duplicates("region").set_index(hist["region"].astype(str).str.strip())[base_year]
    iso_by_name = name_to_iso()

    records, unmatched, no_base = [], [], []
    for _, row in proj.iterrows():
        country_name = str(row["region"]).strip()
        iso = iso_by_name.get(country_name)
        if iso is None:
            unmatched.append(country_name)
            continue
        pop0 = base_pop.get(country_name, np.nan)
        if not np.isfinite(pop0) or pop0 <= 0:
            no_base.append(country_name)
            continue
        vals = {base_year: 1.0, **{yr: float(row[yr]) / pop0 for yr in year_cols}}
        vals["scenario"] = str(row["scenario"]).strip()
        vals["ISO"] = iso
        records.append(vals)

    for names, what in ((unmatched, "could not be mapped to ISO-3"), (no_base, f"have no {base_year} population")):
        if names:
            unique = sorted(set(names))
            logger.warning("%d country name(s) %s and were skipped:\n  %s", len(unique), what, "\n  ".join(unique))

    df = pd.DataFrame(records).set_index(["scenario", "ISO"])
    df.columns = [int(c) for c in df.columns]
    df = df[sorted(df.columns)].sort_index()
    if not df.index.is_unique:
        raise ValueError(f"{xlsx_path}: several country names map to the same (scenario, ISO)")
    return df


def _continuation(f_end: np.ndarray, f_ref: np.ndarray, window: float, dt: np.ndarray, variant: dict) -> np.ndarray:
    mode = variant.get("mode", "constant")
    if mode == "constant":
        return np.repeat(f_end[:, None], len(dt), axis=1)
    if mode == "rate":
        return f_end[:, None] * (1.0 + float(variant["annual"])) ** dt[None, :]
    if mode == "trend":
        with np.errstate(divide="ignore", invalid="ignore"):
            r0 = np.where((f_end > 0) & (f_ref > 0), np.log(f_end / f_ref) / window, 0.0)  # log rate per year
        h = float(variant.get("half_life") or 0.0)
        # integral of r0 * 0.5**(t/h) from 0 to dt  (= r0 * dt without decay)
        cum = dt if h <= 0 else h / np.log(2.0) * (1.0 - 0.5 ** (dt / h))
        return f_end[:, None] * np.exp(r0[:, None] * cum[None, :])
    raise ValueError(f"unknown continuation mode {mode!r} (constant / trend / rate)")


def extend_growth_factors(growth_df: pd.DataFrame, variant: dict, to_year: int = 2150,
                          step: int = 5) -> pd.DataFrame:
    """Append year columns every `step` years up to `to_year`, continued per `variant`.

    constant holds the last level; trend continues the mean log rate of the last
    `window` years, decaying with half-life `half_life` years (0 = no decay); rate
    applies the fixed annual rate `annual` (-0.005 = -0.5 %/yr).
    """
    years = sorted(int(c) for c in growth_df.columns)
    last = years[-1]
    window = int(variant.get("window", 25))
    ref_year = max((y for y in years if y <= last - window), default=years[0])
    new_years = np.arange(last + step, to_year + 1, step)
    if len(new_years) == 0:
        return growth_df.copy()
    f_end = growth_df[last].to_numpy(float)
    f_ref = growth_df[ref_year].to_numpy(float)
    ext = _continuation(f_end, f_ref, float(last - ref_year), (new_years - last).astype(float), variant)
    out = pd.concat([growth_df, pd.DataFrame(ext, index=growth_df.index, columns=new_years.tolist())], axis=1)
    out.columns = [int(c) for c in out.columns]
    return out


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
) -> dict[str, np.ndarray]:
    """Map each output name to its per-geogunit factor array.

    Years after the last projected year get one map per VARIANTS continuation.
    """
    missing = sorted(set(ssps) - set(growth_df.index.get_level_values("scenario")))
    if missing:
        raise ValueError(f"SSPs {missing} are not in the growth table")
    last = max(growth_df.columns)
    extended = {}
    if max(years) > last:
        to_year = -(-max(years) // 5) * 5
        extended = {name: extend_growth_factors(growth_df, spec, to_year) for name, spec in VARIANTS.items()}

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


def open_catalog(catalog_path: Path, data_root: Path) -> hydromt.DataCatalog:
    catalog = hydromt.DataCatalog(fallback_lib=None)
    catalog.from_yml(str(catalog_path), root=str(data_root))
    return catalog


def make_maps(catalog: hydromt.DataCatalog, out_dir: Path, ssps: list[str], years: list[int],
              bbox: list[float]) -> list[Path]:
    """Write one population-count GeoTIFF per scenario on the WorldPop grid; return the paths.

    A cell's country is its WRI geogunit_107 unit (nearest neighbour) looked up in the
    FLOPROS ISO column; the country's factor scales the cell uniformly. Cells without a
    geogunit, or whose country has no projection, keep the 2020 count.
    """
    growth_df = load_ssp_growth_factors(catalog.get_source(GROWTH_TABLE).path)
    iso_column = catalog.get_dataframe(ISO_TABLE)["ISO"]
    iso_by_geogunit = {int(gid): str(iso) for gid, iso in iso_column.items() if pd.notna(iso)}
    factors = scenario_factors(growth_df, iso_by_geogunit, ssps, years)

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
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory the catalog's relative paths resolve against")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=CATALOG, help="default: %(default)s")
    parser.add_argument("--ssps", nargs="+", default=DEFAULT_SSPS, help="default: %(default)s")
    parser.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS,
                        help="default: 2025-2100 every 5 years; a year after 2100 gives one map per "
                             f"continuation variant ({', '.join(VARIANTS)})")
    parser.add_argument("--bbox", nargs=4, type=float, default=[-180.0, -90.0, 180.0, 90.0],
                        metavar=("W", "S", "E", "N"), help="lon/lat bounds, EPSG:4326 (default: global)")
    parser.add_argument("--quicklook", action="store_true",
                        help="also write quicklook_ratio_to_2020.png for the last year")
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"--data-root {args.data_root} is not a directory")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    catalog = open_catalog(args.catalog, args.data_root)
    years = sorted(args.years)
    paths = make_maps(catalog, args.out_dir, args.ssps, years, args.bbox)
    logger.info("wrote %d maps to %s", len(paths), args.out_dir)
    if args.quicklook:
        last_year = [p for p in paths if p.stem.split("_")[2] == str(years[-1])]
        plot_quicklook(last_year, catalog.get_source(POPULATION).path, args.out_dir / "quicklook_ratio_to_2020.png")


if __name__ == "__main__":
    main()
