"""Data locations of the coastal RFA review, resolved from the pipeline config when called.

Production inputs (storm-tide product, scenario NetCDFs, MDT station file) come from the same
config keys the pipeline reads, so a rebuilt boundary product is picked up on the next run.
`<study>` in the scripts' usage lines is `study_dir()`: <paths.investigations_root>/coastal_rfa.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import boundaries  # noqa: E402
from config_utils import catalog_source_path, load_config  # noqa: E402

CONFIG = REPO / "snakemake_workflow" / "config" / "config.yml"
RFA_SOURCE = "coastal_rfa_v2"


def config(config_path: str | None = None) -> dict:
    """Load `config_path`, else $GFM_CONFIG_PATH (the HPC view on the cluster), else config.yml."""
    return _load(config_path or os.environ.get("GFM_CONFIG_PATH", str(CONFIG)))


@lru_cache(maxsize=None)
def _load(config_path: str) -> dict:
    return load_config(config_path)


def study_dir() -> Path:
    """Return <paths.investigations_root>/coastal_rfa."""
    return Path(config()["paths"]["investigations_root"]) / "coastal_rfa"


def data_dir() -> Path:
    return study_dir() / "data"


def figures_dir() -> Path:
    return study_dir() / "figures"


def rfa_path() -> Path:
    return catalog_source_path(config(), RFA_SOURCE)


def land_polygons_path() -> Path:
    return catalog_source_path(config(), "land_polygons")


def coast_rp_paths() -> dict[str, Path]:
    """Return COAST-RP total, ETC and TC files (the ETC/TC parts sit next to the catalog's total)."""
    total = catalog_source_path(config(), "coast_rp")
    return {"total": total, "etc": total.with_name("COAST-RP_ETC.nc"), "tc": total.with_name("COAST-RP_TC.nc")}


def product_dir() -> Path:
    return Path(config()["boundary_conditions"]["storm_tide_product_dir"])


def production_levels_path() -> Path:
    return boundaries.storm_tide_levels_path(config(), coast_rp_paths()["total"])


def production_hydrographs_path() -> Path:
    return boundaries.storm_tide_hydrograph_path(config())


def scenario_path(return_period: int, waterlevel_name: str = "SLR_0") -> tuple[Path, str]:
    """Return (NetCDF, variable) of the pipeline's scenario levels (DEM datum) at an RP and SLR level."""
    bc = config()["boundary_conditions"]
    fmt = {"return_period": f"RP{return_period}", "waterlevel_name": waterlevel_name}
    return Path(bc["waterlevel_nc_dir"]) / bc["nc_filename_template"].format(**fmt), bc["nc_variable_template"].format(**fmt)


def mdt_stations_path() -> Path:
    return Path(boundaries.static_level_inputs(config())["mdt_path"])


def geoid_offset_path() -> Path:
    """EGM2008 - XGM2019e geoid offset raster (m) the DEM correction adds."""
    return Path(config()["vertical_datum_correction"]["offset_raster_path"])


def ibtracs_path() -> Path:
    return catalog_source_path(config(), "ibtracs")


def era5_waves_dir() -> Path:
    """Hourly ERA5 wave cells of preparation/download_era5_wave_timeseries.py (not in the data catalog)."""
    return Path(os.environ.get("GFM_ERA5_WAVES_DIR", Path(config()["paths"]["root"]) / "inputs" / "ERA5_waves"))


def gauge_check_path() -> Path:
    """Single-site gauge levels of studies/boundary_forcing (level_product_gauges.py)."""
    return Path(config()["paths"]["investigations_root"]) / "boundary_forcing" / "product_checks" / "gauge_check.parquet"


def production_stamp() -> str:
    """Identify the production build compared against: levels file path and modification time."""
    path = production_levels_path()
    return f"{path} (modified {os.path.getmtime(path):.0f})"
