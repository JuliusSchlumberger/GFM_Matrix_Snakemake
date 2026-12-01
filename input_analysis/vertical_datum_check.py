"""Check the vertical reference of land and water (docs/methods_01 section 4): tables and figures.

Sea level in DeltaDTM's frame is the mean sea surface minus EGM2008, whatever the errors of either geoid;
it is compared with MDT + convention shift - geoid offset for several geoids, on the open ocean, along the coast and
at tide gauges tied to GNSS. The sea surface the MDT was made from minus the MDT gives back the producer's geoid, against
which every combination of level surface and tide system is tested (`convention_candidates`). The land leg, DeltaDTM + EGM2008, is compared with ICESat-2 ground heights above the
ellipsoid at coastal lowlands worldwide (SITES), and land height above mean sea level with lidar in the USA and England.

`fetch` downloads the public inputs into --work-dir (NGA's EGM2008 grid, PSMSL records and
ellipsoidal links, ICESat-2 ATL08 from OpenAltimetry, NOAA gauge datums, 3DEP heights next to the gauges); `run` writes
the tables there and the figures into --fig-dir. The CNES-CLS22 mean sea surface and MDT come from the data catalog (AVISO account).
<data_root> is only read.

Usage:
    python input_analysis/vertical_datum_check.py fetch|run [--work-dir .cleanup_baseline/vertical_datum_check] [--fig-dir <work-dir>/figures]
"""

import argparse
import datetime
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyproj  # noqa: E402
import pyproj.network  # noqa: E402
import rasterio  # noqa: E402
import xarray as xr  # noqa: E402
from rasterio._err import CPLE_AppDefinedError, CPLE_FileIOError, CPLE_OpenFailedError  # noqa: E402
from rasterio.errors import WarpOperationError  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from scipy.ndimage import (  # noqa: E402
    distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter, minimum_filter,
)
from scipy.spatial import cKDTree  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, MUTED, VERTICAL_REFERENCE_STYLES, apply_style, panel_letters,
    save_figure, style_axes_muted, write_caption,
)
from config_utils import get_data_catalog, load_config, retry_transient_io  # noqa: E402
from mdt_conventions import (  # noqa: E402
    EGM2008_GRID_POTENTIAL_M2_S2, GM_M3_S2, mdt_convention_shift, mdt_reference_potential,
)
from rasters import decode_dem_cm  # noqa: E402
from vertical_datum import (  # noqa: E402
    EGM2008_RADIUS_M, compute_geoid_offset_grid, geoid_height_grid, tide_free_coefficients,
)

URLS = {
    "egm2008_grid.tif": "https://cdn.proj.org/us_nga_egm08_25.tif",
    "psmsl_links.csv": "https://psmsl.org/data/obtaining/ellipsoidal_links.csv",
    "psmsl_rlr.zip": "https://psmsl.org/data/obtaining/rlr.annual.data/rlr_annual.zip",
}
NOAA = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/"
EPQS = "https://epqs.nationalmap.gov/v1/json?units=Meters&wkid=4326&includeDate=false"
OPENALTIMETRY = "https://openaltimetry.earthdatacloud.nasa.gov/data/api/icesat2/"
OSGM15 = "uk_os_OSGM15_GB.tif"  # PROJ network grid, ODN -> ETRS89

MAX_LAT = 66.0
COAST_STEP = 4  # every 4th coastal station of the MDT station file
OCEAN_MAX_LAT, OCEAN_MIN_COAST_KM, OCEAN_SMOOTH_DEG = 60.0, 200.0, 1.2
GAUGE_YEARS, GAUGE_MIN_YEARS = (1993, 2012), 10  # the MDT's period
GAUGE_MAX_LINK_M, GAUGE_MAX_SD_M, GAUGE_MAX_SPREAD_M, GAUGE_MAX_KM = 10_000, 0.05, 0.1, 30.0
MAX_ABS_M = 4.0  # beyond: the mean sea surface is not a coastal sea level (inland cells, fjords)
DTM_PATCH_PX, DTM_FLAT_M, DTM_LAND_M, DTM_POINTS = 150, 0.5, (0.5, 6.0), 14
US_MDT_MAX_DEG = 0.5
MSL_EPOCH_SHIFT_M = 0.03  # NOAA's MSL 1983-2001 against the MDT's 1993-2012
ENGLAND_TILES, ENGLAND_COARSEN, ENGLAND_LAND_M = 60, 12, (1.0, 8.0)
GRASS_CROP = (30, 40)  # ESA WorldCover
BOOTSTRAPS, BLOCK_DEG = 300, 3.0
ICESAT2_START, ICESAT2_DAYS = datetime.date(2020, 1, 1), 182  # two 91-day repeat cycles
ICESAT2_HALF_DEG = 0.6  # half width of a site's box
ICESAT2_NO_VALUE = 1e30  # ATL08's fill value; as canopy height: open ground
ICESAT2_MIN_POINTS = 100
SITES = (  # coastal lowlands: (name, lon, lat)
    ("Mekong", 106.0, 9.6), ("Red River", 106.4, 20.3), ("Chao Phraya", 100.5, 13.6), ("Irrawaddy", 95.2, 16.2),
    ("Selangor-Perak", 101.0, 3.7), ("Kelantan-Pattani", 101.9, 6.4), ("Riau", 102.9, 0.5), ("Musi", 105.2, -2.7),
    ("Karawang", 107.3, -6.2), ("Demak", 110.7, -6.9), ("Mahakam", 117.3, -0.6), ("Barito", 114.6, -3.2),
    ("Kapuas", 109.4, -0.2), ("Rajang", 111.4, 2.2), ("Central Luzon", 120.7, 14.9), ("South Papua", 138.8, -7.6),
    ("Ganges", 88.8, 22.2), ("Meghna", 90.7, 22.7), ("Mahanadi", 86.5, 20.4), ("Godavari-Krishna", 81.2, 16.2),
    ("Cauvery", 79.6, 10.8), ("Indus", 67.8, 24.3),
    ("Pearl River", 113.4, 22.7), ("Yangtze", 121.3, 31.6), ("Jiangsu", 120.4, 33.4), ("Yellow River", 118.6, 37.6),
    ("Liao", 121.9, 40.9), ("Saga", 130.2, 33.2), ("Saemangeum", 126.8, 35.8), ("West Taiwan", 120.3, 23.6),
    ("Nile", 31.0, 31.1), ("Senegal", -16.2, 16.2), ("Casamance", -16.2, 13.1), ("Volta", 0.7, 6.0), ("Niger", 6.2, 5.0),
    ("Zambezi", 36.1, -18.6), ("Limpopo", 33.5, -25.0), ("Rufiji", 39.2, -7.9), ("Shatt al-Arab", 48.4, 30.4),
    ("Amazon", -50.2, 0.3), ("Orinoco", -61.2, 8.9), ("Guyana", -58.1, 6.6), ("Parana", -58.7, -34.1),
    ("Magdalena", -74.6, 10.6), ("Guayas", -79.8, -2.3), ("Tabasco", -92.8, 18.2), ("Sinaloa", -107.8, 24.7),
    ("Mississippi", -90.5, 29.7), ("Everglades", -80.8, 25.7), ("Pamlico", -76.4, 35.6), ("Sacramento", -121.7, 38.1),
    ("Fraser", -122.9, 49.1),
    ("Netherlands", 4.9, 52.6), ("The Wash", 0.2, 52.8), ("Elbe", 9.0, 53.9), ("Vistula", 19.1, 54.2), ("Po", 12.1, 45.1),
    ("Rhone", 4.5, 43.6), ("Ebro", 0.6, 40.8), ("Danube", 29.0, 45.1),
    ("Fly River", 142.7, -8.5), ("Carpentaria", 140.9, -17.4), ("Adelaide River", 131.3, -12.4), ("Burdekin", 147.2, -19.7),
    ("Hauraki", 175.5, -37.3),
)
POTENTIALS = (  # level surfaces an MDT or DEM may count from (m2/s2)
    ("IHRS 2015", 62_636_853.4), ("EGM2008 grid", EGM2008_GRID_POTENTIAL_M2_S2), ("IERS", 62_636_856.0), ("WGS84 ellipsoid", 62_636_851.71),
    ("T/P ellipsoid", None),  # from the MDT file
)
OCEANS = (  # (name, lat min, lat max, lon min, lon max)
    ("South-east Asian seas", -11, 24, 92, 130), ("North Indian Ocean", -5, 24, 45, 92), ("Western Pacific", -20, 20, 130, 180),
    ("South Atlantic", -50, 0, -40, 10), ("North Atlantic", 10, 55, -70, -15), ("South-east Pacific", -55, 0, -160, -85),
    ("Southern Indian Ocean", -55, -10, 40, 110),
)
EXAMPLES = (("Mekong", 106.0, 9.6), ("West Taiwan", 120.3, 23.6), ("Elbe", 9.0, 53.9))  # figure_misalignment (d)
OPTIONS = ("no conversion (EGM2008)", "GOCO06s, degree 300", "XGM2019e, degree 719", "XGM2019e, degree 2190",
           "GOCO06s restored alone")
USED = "XGM2019e, degree 2190"
XGM_MAX_DEGREE, GOCO_MAX_DEGREE = 2190, 300
TRUNCATIONS = (150, 200, 250, 300, 400, 540, 719, 1080, 1500, XGM_MAX_DEGREE)  # maximum degrees of figure_short_wavelengths
# Seeger & Minderhoud (2026), Supplementary Data 2, sheet MDTaboveGeoid, 90 m: sea level above EGM2008, mean and standard
# deviation (m); boxes (lat min, lat max, lon min, lon max) approximate their regions.
PUBLISHED_LEVELS = {
    "Southeast Asia": ((-11, 24, 92, 142), 0.89, 0.60), "East Africa": ((-27, 13, 32, 52), 0.56, 0.55),
    "Central America, Caribbean": ((7, 24, -98, -59), 0.43, 0.56), "Australia": ((-40, -10, 112, 155), 0.91, 0.32),
    "Northern and western Europe": ((43, 66, -12, 15), 0.04, 0.32), "USA, Canada": ((30, 66, -165, -55), 0.08, 0.37),
    "Global without Antarctica": ((-60, 90, -181, 181), 0.24, 0.52),
}
GEOID_ROWS = (  # figure_short_wavelengths (e, f): (series, degree, label)
    ("goco", 300, "GOCO06s to 300, nothing above"), ("xgm", 300, "XGM2019e to 300, nothing above"),
    ("goco_xgm", 300, "GOCO06s to 300, XGM2019e above"), ("goco_xgm", 200, "GOCO06s to 200, XGM2019e above"),
    ("xgm", 2190, "XGM2019e to 2190 (used)"), ("egm", 2190, "EGM2008 to 2190"),
)
SCATTER_CELL_DEG, SCATTER_CELL_MIN = 2, 5  # figure_short_wavelengths' maps; stations per cell
TRANSECT = ((106.0, -5.6), (115.5, -6.4))  # (lon, lat) ends
# (name, lat min, lat max, lon min, lon max), later rows win
REGIONS = (
    ("Europe N/W", 43, 66, -12, 15), ("Baltic", 53, 66, 15, 31), ("Mediterranean", 30, 43, -6, 37),
    ("US Atlantic+Gulf", 24, 47, -98, -60), ("US/CA Pacific", 30, 61, -165, -115),
    ("Caribbean/C America", 7, 24, -98, -59), ("S America", -56, 7, -82, -34), ("W Africa", -35, 20, -19, 15),
    ("E Africa/Arabia", -35, 30, 32, 60), ("S Asia", 5, 26, 60, 92), ("SE Asia", -11, 24, 92, 125),
    ("SE Asia", -11, 10, 125, 142), ("Philippines", 5, 20, 117, 128), ("E Asia/Japan", 24, 50, 115, 146),
    ("Australia/NZ", -48, -11, 112, 180), ("Pacific islands", -25, 24, 146, 180),
    ("Arctic Canada/Greenland", 60, 66, -100, -10),
)


def p2(lat: np.ndarray) -> np.ndarray:
    return 1.5 * np.sin(np.radians(lat)) ** 2 - 0.5


def mad_sd(x) -> float:
    """Return the robust standard deviation (1.4826 x median absolute deviation)."""
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def region_of(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    out = np.full(len(lat), "other", dtype=object)
    for name, la0, la1, lo0, lo1 in REGIONS:
        out[(lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)] = name
    return out


def bilinear(grid: np.ndarray, lat0: float, dlat: float, lon0: float, dlon: float, lat, lon) -> np.ndarray:
    """Sample a global grid (cell-centre origin lat0 / lon0) at points, wrapping in longitude."""
    rows = (np.asarray(lat) - lat0) / dlat
    cols = ((np.asarray(lon) - lon0) % 360.0) / dlon
    return map_coordinates(grid, [rows, cols], order=1, mode="grid-wrap")


def ellipsoid_rise(lat, semi_major_axis_m: float, inverse_flattening: float) -> np.ndarray:
    """Return the height (m) above WGS84 of a point on the given ellipsoid at geodetic latitudes."""
    lat = np.asarray(lat, dtype=float)
    to_wgs84 = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=cart +a={semi_major_axis_m} +rf={inverse_flattening} +step +inv +proj=cart +ellps=WGS84")
    return to_wgs84.transform(np.zeros_like(lat), lat, np.zeros_like(lat))[2]


def _from_share(read, *args, **kwargs):
    """Call a function that opens and reads files under <data_root>, retrying when the share drops out.

    GDAL's warper and netCDF4 report a failed read as errors that are no OSError; those are retried too.
    """
    def attempt():
        try:
            return read(*args, **kwargs)
        except WarpOperationError as e:
            if not isinstance(e.__cause__, (CPLE_AppDefinedError, CPLE_FileIOError, CPLE_OpenFailedError)):
                raise
            raise OSError(f"{e}: {e.__cause__}") from e
        except RuntimeError as e:
            if not str(e).startswith("NetCDF:"):
                raise
            raise OSError(str(e)) from e

    attempt.__name__ = read.__name__
    return retry_transient_io(attempt)


def _listed(root: Path, relative: str) -> bool:
    # Path.exists() is also False while the share is away; listing the folders raises instead.
    here = root
    for part in Path(relative).parts:
        if part not in _from_share(os.listdir, here):
            return False
        here = here / part
    return True


def _load_dataset(path: Path, variables: list[str] | None = None) -> xr.Dataset:
    with xr.open_dataset(path) as ds:
        return (ds[variables] if variables else ds).load()


def _read_band(path: Path, step: int) -> tuple[np.ndarray, rasterio.Affine, object]:
    with rasterio.open(path) as src:
        return src.read(1)[::step, ::step], src.transform, src.crs


def _read_window(path: Path, window: Window) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, window=window, boundless=True, fill_value=src.nodata).astype(np.float32)


def _warp(path: Path, shape, dtype, fill, **kwargs) -> np.ndarray:
    out = np.full(shape, fill, dtype)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, **kwargs)
    return out


def _degree_variance(path: Path) -> np.ndarray:
    variance = np.zeros(301)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if p and p[0] in ("gfc", "gfct") and len(p) >= 7 and int(p[1]) <= 300:
                variance[int(p[1])] += sum(float(v.lower().replace("d", "e")) ** 2 for v in p[5:7])
    return variance


class Inputs:
    """Config paths and the cached public inputs; grids load once."""

    def __init__(self, config_path: Path, work: Path):
        self.config, self.work = load_config(config_path), work
        catalog = get_data_catalog(REPO / self.config["paths"]["hydromt_data_catalog"], root=self.config["paths"]["root"])
        self.root = Path(self.config["paths"]["root"])
        self.path = {k: Path(catalog.get_source(k).path)
                     for k in ("mdt_cnes_cls22", "mss_cnes_cls22", "egm2008_geoid", "goco06s", "xgm2019e", "deltadtm")}
        ds = _from_share(_load_dataset, self.path["mdt_cnes_cls22"])
        self.mdt = np.squeeze(ds["mdt"].values).astype(float)
        self.mdt_lat, self.mdt_lon = ds["latitude"].values.astype(float), ds["longitude"].values.astype(float)
        self.potential = mdt_reference_potential(ds, str(self.path["mdt_cnes_cls22"]))
        yy, xx = np.nonzero(np.isfinite(self.mdt))
        self._tree = cKDTree(_xyz(self.mdt_lat[yy], self.mdt_lon[xx]))
        self._cells = (yy, xx)
        self._coefficients: dict[str, np.ndarray] = {}

    def shift(self, lat) -> np.ndarray:
        return mdt_convention_shift(np.asarray(lat), reference_potential_m2_s2=self.potential)

    def nearest_mdt(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Return the MDT (m) of the nearest ocean cell and its distance (km)."""
        dist, i = self._tree.query(_xyz(np.asarray(lat), np.asarray(lon)))
        yy, xx = self._cells
        return self.mdt[yy[i], xx[i]], dist * 6371.0

    def load_surfaces(self) -> None:
        ds = _from_share(_load_dataset, self.path["mss_cnes_cls22"], ["mssh", "crs"])
        # Above the ellipsoid its crs variable names; converted to WGS84, the EGM2008 grid's.
        ellipsoid = ds["crs"].attrs
        rise = ellipsoid_rise(ds["latitude"].values, ellipsoid["semi_major_axis"], ellipsoid["inverse_flattening"])
        mss = ds["mssh"].values.astype(np.float32) + rise[:, None].astype(np.float32)
        self._mss = (mss, float(ds.latitude[0]), float(ds.longitude[0]))
        with rasterio.open(self.work / "egm2008_grid.tif") as src:
            self._egm, self._egm_t = src.read(1), src.transform

    def egm2008(self, lat, lon) -> np.ndarray:
        t = self._egm_t
        return bilinear(self._egm, t.f + t.e / 2, t.e, t.c + t.a / 2, t.a, lat, lon)

    def sea_level(self, lat, lon) -> np.ndarray:
        """Return mean sea surface minus EGM2008 (m): sea level in DeltaDTM's frame; NaN outside the surface."""
        mss, la0, lo0 = self._mss
        level = bilinear(mss, la0, 1 / 60, lo0, 1 / 60, lat, lon) - self.egm2008(lat, lon)
        lat = np.asarray(lat)
        return np.where((lat >= la0) & (lat <= la0 + (mss.shape[0] - 1) / 60), level, np.nan)

    def offset(self, option: str, lat, lon) -> np.ndarray:
        """Return N_EGM2008 - N_option (m) at points; each grid is computed once and cached."""
        if option == OPTIONS[0]:
            return np.zeros(len(lat))
        cache = self.work / f"offset_{option.split(',')[0].replace(' ', '_')}_{option.split()[-1]}.npz"
        if not cache.exists():
            print(f"computing the offset '{option}'", flush=True)
            grid, step = self._offset_grid(option)
            np.savez(cache, grid=grid, step=step)
        with np.load(cache) as z:
            grid, step = z["grid"], float(z["step"])
        return bilinear(grid, 90 - step / 2, -step, -180 + step / 2, step, lat, lon)

    def _offset_grid(self, option: str) -> tuple[np.ndarray, float]:
        egm = self.path["egm2008_geoid"]
        if option == "GOCO06s restored alone":
            # N_EGM2008 (degree 1080) - N_GOCO06s: the MDT plus GOCO06s alone against the full EGM2008.
            lmax, step = 1080, 0.1
            diff = (_from_share(tide_free_coefficients, egm, lmax, GM_M3_S2, EGM2008_RADIUS_M)
                    - _from_share(tide_free_coefficients, self.path["goco06s"], lmax, GM_M3_S2, EGM2008_RADIUS_M))
            diff[:, :2, :] = 0.0
            return geoid_height_grid(diff, GM_M3_S2, EGM2008_RADIUS_M, step), step
        key, lmax, step = {"GOCO06s, degree 300": ("goco06s", None, 0.25), "XGM2019e, degree 719": ("xgm2019e", 719, 0.1),
                           USED: ("xgm2019e", None, 0.05)}[option]
        return _from_share(compute_geoid_offset_grid, self.path[key], egm, step, lmax)[0], step


    def truncated_geoid(self, key: str, lmax: int, lat, lon) -> np.ndarray:
        """Return a model's tide-free geoid (m, degrees 2 to lmax, EGM2008's GM and radius) at points; cached."""
        cache = self.work / f"geoid_{key}_{lmax}.npz"
        if not cache.exists():
            print(f"computing {key} to degree {lmax}", flush=True)
            if key not in self._coefficients:
                top = {"xgm2019e": XGM_MAX_DEGREE, "goco06s": GOCO_MAX_DEGREE}[key]
                self._coefficients[key] = _from_share(tide_free_coefficients, self.path[key], top, GM_M3_S2, EGM2008_RADIUS_M)
            coefficients = self._coefficients[key][:, : lmax + 1, : lmax + 1].copy()
            coefficients[:, :2, :] = 0.0
            step = 0.1 if lmax <= 400 else 0.05
            np.savez(cache, grid=geoid_height_grid(coefficients, GM_M3_S2, EGM2008_RADIUS_M, step), step=step)
        with np.load(cache) as z:
            grid, step = z["grid"], float(z["step"])
        return bilinear(grid, 90 - step / 2, -step, -180 + step / 2, step, lat, lon)


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


# ── fetch ─────────────────────────────────────────────────────────────────────


def _get_json(url: str, tries: int = 3):
    for k in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=40))
        except (OSError, ValueError):
            if k == tries - 1:
                return None
    return None


def fetch(inp: Inputs) -> None:
    for name, url in URLS.items():
        target = inp.work / name
        if not target.exists():
            print(f"downloading {url}", flush=True)
            tmp = target.with_suffix(target.suffix + ".part")
            request = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(request, timeout=600) as src, open(tmp, "wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
            tmp.replace(target)
    if not (inp.work / "noaa_datums.json").exists():
        _fetch_noaa_datums(inp.work / "noaa_datums.json")
    if not (inp.work / "icesat2_ground.csv").exists():
        _fetch_icesat2(inp.work / "icesat2_ground.csv")
    if not (inp.work / "us_land.csv").exists():
        _fetch_us_land(inp)


def _fetch_icesat2(target: Path) -> None:
    """Write the ATL08 ground heights (m above WGS84) of segments without canopy in every site's box."""
    days = [str(ICESAT2_START + datetime.timedelta(k)) for k in range(ICESAT2_DAYS)]
    parts = []
    for name, lon, lat in SITES:
        h = ICESAT2_HALF_DEG
        box = f"minx={lon - h}&miny={lat - h}&maxx={lon + h}&maxy={lat + h}&client=portal&outputFormat=json"

        def tracks(day: str) -> list[tuple[str, int]]:
            answer = _get_json(f"{OPENALTIMETRY}getTracks?date={day}&{box}")
            return [(day, t) for t in answer["output"]["track"]] if answer else []

        def ground(item: tuple[str, int]):
            answer = _get_json(f"{OPENALTIMETRY}atl08?date={item[0]}&{box}&trackId={item[1]}")
            if not answer or not answer.get("series"):
                return None
            return answer["dataStartTime"], [p for s in answer["series"] for p in s["lat_lon_elev_canopy"]]

        with ThreadPoolExecutor(8) as pool:
            items = [x for found in pool.map(tracks, days) for x in found]
            # The same pass is listed under two neighbouring dates.
            passes = dict(r for r in pool.map(ground, items) if r)
        rows = [p for points in passes.values() for p in points if p[2] < ICESAT2_NO_VALUE <= p[3]]
        print(f"  {name}: {len(passes)} passes, {len(rows)} segments", flush=True)
        parts.append(pd.DataFrame(rows, columns=["lat", "lon", "height_m", "canopy"])[["lat", "lon", "height_m"]].assign(site=name))
    pd.concat(parts).to_csv(target, index=False)


def _fetch_noaa_datums(target: Path) -> None:
    stations = _get_json(NOAA + "stations.json?type=waterlevels")["stations"]

    def one(s: dict):
        d = _get_json(NOAA + f"stations/{s['id']}/datums.json?units=metric")
        values = {x["name"]: x["value"] for x in (d or {}).get("datums") or []}
        if "NAVD88" in values and "MSL" in values:
            return {"id": s["id"], "lon": s["lng"], "lat": s["lat"], "msl_navd88_m": values["MSL"] - values["NAVD88"]}
        return None

    with ThreadPoolExecutor(8) as pool:
        rows = [r for r in pool.map(one, stations) if r]
    target.write_text(json.dumps(rows))


def _fetch_us_land(inp: Inputs) -> None:
    """Pair flat DeltaDTM cells near the gauges with 3DEP lidar heights (NAVD88)."""
    rng = np.random.default_rng(3)
    points = []
    with _from_share(rasterio.open, inp.path["deltadtm"]) as dtm:  # grid and nodata only; _read_window reads the pixels
        for g in json.loads((inp.work / "noaa_datums.json").read_text()):
            if not (24 < g["lat"] < 49.5 and g["lon"] < -66):
                continue
            col, row = ~dtm.transform * (g["lon"], g["lat"])
            window = Window(int(col) - DTM_PATCH_PX, int(row) - DTM_PATCH_PX, 2 * DTM_PATCH_PX, 2 * DTM_PATCH_PX)
            z = _from_share(_read_window, inp.path["deltadtm"], window)
            bad = (z == dtm.nodata) | ~np.isfinite(z)
            filled = np.where(bad, 1e6, z)
            flat = (maximum_filter(filled, 5) - minimum_filter(filled, 5)) < DTM_FLAT_M
            cells = np.argwhere(flat & ~bad & (z > DTM_LAND_M[0]) & (z < DTM_LAND_M[1]))
            if len(cells) < 30:
                continue
            t = dtm.window_transform(window)
            for r, c in cells[rng.choice(len(cells), DTM_POINTS, replace=False)]:
                points.append((g["id"], g["lon"], g["lat"], g["msl_navd88_m"], *(t * (c + 0.5, r + 0.5)), float(z[r, c])))
    d = pd.DataFrame(points, columns=["gauge", "gauge_lon", "gauge_lat", "msl_navd88_m", "lon", "lat", "deltadtm_m"])

    def height(xy) -> float:
        answer = _get_json(f"{EPQS}&x={xy[0]:.6f}&y={xy[1]:.6f}")
        value = float((answer or {}).get("value") or np.nan)
        return value if value > -50 else np.nan

    with ThreadPoolExecutor(6) as pool:
        d["lidar_navd88_m"] = list(pool.map(height, zip(d.lon, d.lat)))
    d.to_csv(inp.work / "us_land.csv", index=False)


# ── checks ────────────────────────────────────────────────────────────────────


def _smooth(field: np.ndarray, valid: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    sigma = OCEAN_SMOOTH_DEG / 2 / step
    weight = gaussian_filter(valid.astype(float), sigma, mode=("nearest", "wrap"))
    return gaussian_filter(np.where(valid, field, 0.0), sigma, mode=("nearest", "wrap")) / np.maximum(weight, 1e-6), weight


def convention_candidates(inp: Inputs) -> tuple[pd.DataFrame, xr.DataArray]:
    """Test level surfaces and tide systems on the geoid the MDT's producer subtracted.

    (CNES-CLS22 mean sea surface - MDT) is that geoid: same producer, period and ellipsoid, no other sea surface.
    It is compared, smoothed and over the open ocean, with GOCO06s in every candidate's conventions; the mean and
    rms (m) are 0 for the right one. Also returns the global field (producer's geoid minus GOCO06s in EGM2008's conventions, m).
    """
    lat, lon = np.meshgrid(inp.mdt_lat, inp.mdt_lon, indexing="ij")
    la, lo = lat.ravel(), lon.ravel()
    step = float(inp.mdt_lat[1] - inp.mdt_lat[0])
    # Both in DeltaDTM's frame: minus EGM2008.
    producer = inp.sea_level(la, lo).reshape(lat.shape) - inp.mdt
    valid = np.isfinite(producer)
    coast_km = distance_transform_edt(np.isfinite(inp.mdt)) * step * 111.0
    ok = valid & (coast_km > OCEAN_MIN_COAST_KM) & (np.abs(lat) < OCEAN_MAX_LAT)
    w = np.cos(np.radians(lat[ok]))
    rows = []
    for geoid in ("GOCO06s, degree 300", USED):
        tide_free = -inp.offset(geoid, la, lo).reshape(lat.shape)  # N_geoid - N_EGM2008 in EGM2008's conventions
        smooth, weight = _smooth(producer - tide_free, valid, step)
        rest = smooth[ok]
        if geoid == "GOCO06s, degree 300":
            field = xr.DataArray(np.where(valid & (weight > 0.3), smooth, np.nan)[::4, ::4], dims=("lat", "lon"),
                                 coords={"lat": inp.mdt_lat[::4], "lon": inp.mdt_lon[::4]})
        for name, potential in POTENTIALS:
            for tide in ("mean_tide", "zero_tide", "tide_free"):
                height = mdt_convention_shift(lat[ok], reference_potential_m2_s2=potential or inp.potential, tide_system=tide)
                e = rest - height
                rows.append({"geoid": geoid, "level surface": name, "tide system": tide, "mean_m": np.average(e, weights=w),
                             "rms_m": np.sqrt(np.average(e**2, weights=w)),
                             "p2_left_m": np.polyfit(p2(lat[ok]), e, 1, w=np.sqrt(w))[0]})
    return pd.DataFrame(rows).sort_values(["geoid", "rms_m"]).reset_index(drop=True), field


def open_ocean(inp: Inputs) -> tuple[pd.DataFrame, pd.DataFrame, xr.Dataset]:
    """Measure MDT - (MSS - EGM2008), the MDT's misalignment, at every ocean cell and explain it.

    Returns the fits of a constant and a P2 term over the open ocean, the zonal means there, and the
    global fields (m): measured (smoothed), predicted from the published constants, and the geoid-shape
    part (EGM2008 minus XGM2019e).
    """
    lat, lon = np.meshgrid(inp.mdt_lat, inp.mdt_lon, indexing="ij")
    diff = inp.mdt - inp.sea_level(lat.ravel(), lon.ravel()).reshape(lat.shape)
    valid = np.isfinite(diff)
    step = float(inp.mdt_lat[1] - inp.mdt_lat[0])
    smooth, weight = _smooth(diff, valid, step)
    coast_km = distance_transform_edt(np.isfinite(inp.mdt)) * step * 111.0
    ok = valid & (coast_km > OCEAN_MIN_COAST_KM) & (np.abs(lat) < OCEAN_MAX_LAT)
    la, lo, y = lat[ok], lon[ok], smooth[ok]
    w = np.cos(np.radians(la))
    basis = np.column_stack([np.ones(len(la)), p2(la)])

    def fit(sel) -> np.ndarray:
        return np.linalg.lstsq(basis[sel] * np.sqrt(w[sel])[:, None], y[sel] * np.sqrt(w[sel]), rcond=None)[0]

    everything = np.arange(len(la))
    k = fit(everything)
    residual = y - basis @ k
    blocks = np.floor(la / 10) * 100 + np.floor(lo / 10)
    members = {b: everything[blocks == b][::25] for b in np.unique(blocks)}
    rng = np.random.default_rng(0)
    keys = list(members)
    boot = np.array([fit(np.concatenate([members[keys[i]] for i in rng.integers(0, len(keys), len(keys))]))
                     for _ in range(BOOTSTRAPS)])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    rows = [{"ocean": "all", "constant_m": k[0], "constant_lo": ci[0, 0], "constant_hi": ci[1, 0], "p2_m": k[1],
             "p2_lo": ci[0, 1], "p2_hi": ci[1, 1], "residual_sd_m": residual.std(), "n": len(la)}]
    basin = np.where((lo > -75) & (lo < 20), "Atlantic", np.where((lo >= 20) & (lo < 115), "Indian", "Pacific"))
    for name in ("Atlantic", "Indian", "Pacific"):
        kb = fit(everything[basin == name])
        rows.append({"ocean": name, "constant_m": kb[0], "p2_m": kb[1], "n": int((basin == name).sum())})
    predicted = -inp.shift([np.degrees(np.arcsin(np.sqrt(1 / 3))), 90.0])  # no tide term at sin^2 = 1/3
    rows.append({"ocean": "predicted", "constant_m": predicted[0], "p2_m": predicted[1] - predicted[0]})
    band = np.floor(la / 2) * 2 + 1
    zonal = pd.DataFrame({"lat": band, "diff": y * w, "w": w}).groupby("lat").sum().reset_index()
    zonal["mean_m"] = zonal["diff"] / zonal["w"]
    zonal["sd_m"] = [y[band == b].std() for b in zonal.lat]
    field = np.where(valid & (weight > 0.3), smooth, np.nan)
    grid = xr.Dataset({"measured_m": (("lat", "lon"), field[::4, ::4]),
                       "predicted_m": (("lat", "lon"), -inp.shift(lat)[::4, ::4]),
                       "in_fit": (("lat", "lon"), ok[::4, ::4])}, coords={"lat": inp.mdt_lat[::4], "lon": inp.mdt_lon[::4]})
    shape = inp.offset(USED, lat[::4, ::4].ravel(), lon[::4, ::4].ravel()).reshape(grid.predicted_m.shape)
    grid["geoid_shape_m"] = (("lat", "lon"), shape)
    return pd.DataFrame(rows), zonal[["lat", "mean_m", "sd_m"]], grid


def ocean_table(grid: xr.Dataset) -> pd.DataFrame:
    """Return the measured and predicted misalignment (m) per ocean, coasts included."""
    rows = []
    for name, la0, la1, lo0, lo1 in OCEANS:
        part = grid.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
        inside = np.isfinite(part.measured_m)
        rows.append({"ocean": name, "cells": int(inside.sum()), "measured_m": float(part.measured_m.mean()),
                     "predicted_m": float(part.predicted_m.where(inside).mean()),
                     "residual_sd_m": float((part.measured_m - part.predicted_m).std())})
    return pd.DataFrame(rows)


def coast(inp: Inputs) -> pd.DataFrame:
    """Return the coastal stations with sea level's error (m) as released and per geoid option."""
    s = _from_share(_load_dataset, Path(inp.config["paths"]["processed_inputs_dir"]) / "MDT_mapped_on_coastal_points.nc")
    d = pd.DataFrame({"lon": s.station_x_coordinate.values, "lat": s.station_y_coordinate.values, "mdt": s.MDT.values})
    d = d.dropna()
    d = d[d.lat.abs() < MAX_LAT].iloc[::COAST_STEP].reset_index(drop=True)
    d["lon"] = (d.lon + 180) % 360 - 180
    d["truth"] = inp.sea_level(d.lat, d.lon)
    d = d[np.isfinite(d.truth) & (d.truth.abs() < MAX_ABS_M)].reset_index(drop=True)
    d["region"] = region_of(d.lat.to_numpy(), d.lon.to_numpy())
    d["as released"] = d.mdt - d.truth
    for option in OPTIONS:
        d[option] = d.mdt + inp.shift(d.lat) - inp.offset(option, d.lat, d.lon) - d.truth
    return d


def coast_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in [("all", d), *d.groupby("region")]:
        rows.append({"region": name, "n": len(g), "mdt_median_m": g.mdt.median(), **{
            f"{o} | {k}": f(g[o]) for o in ("as released", *OPTIONS)
            for k, f in (("median", np.median), ("sd", mad_sd), ("share>0.5m", lambda e: float((e.abs() > 0.5).mean())))}})
    return pd.DataFrame(rows)


def bootstrap_gain(d: pd.DataFrame) -> pd.DataFrame:
    """Return the change in scatter (m) from EGM2008 to the used geoid per region, with a block bootstrap."""
    rng = np.random.default_rng(0)
    rows = []
    for name, g in d.groupby("region"):
        blocks = (np.floor(g.lat / BLOCK_DEG) * 1000 + np.floor(g.lon / BLOCK_DEG)).to_numpy()
        members = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
        before, after = g[OPTIONS[0]].to_numpy(), g[USED].to_numpy()
        boot = []
        for _ in range(BOOTSTRAPS):
            i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
            boot.append(mad_sd(after[i]) - mad_sd(before[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"region": name, "blocks": len(members), "sd_egm2008_m": mad_sd(before), "sd_used_m": mad_sd(after),
                     "change_lo": lo, "change_hi": hi})
    return pd.DataFrame(rows)


def gauges(inp: Inputs) -> pd.DataFrame:
    """Return the GNSS-tied PSMSL gauges with mean sea level above EGM2008 (m) and the errors per option."""
    links = pd.read_csv(inp.work / "psmsl_links.csv")
    links.columns = ["id", "gps", "h", "u", "rate", "rate_u", "epoch", "solution", "start", "end", "dist"]
    with zipfile.ZipFile(inp.work / "psmsl_rlr.zip") as z:
        names = z.namelist()
        listing = next(n for n in names if n.endswith("filelist.txt"))
        stations = pd.read_csv(io.StringIO(z.read(listing).decode("latin1")), sep=";", header=None,
                               names=["id", "lat", "lon", "name", "coast", "station", "flag"]).set_index("id")
        rows = []
        for gid, g in links.groupby("id"):
            files = [n for n in names if n.endswith(f"/{gid}.rlrdata")]
            if gid not in stations.index or not files:
                continue
            a = pd.read_csv(io.StringIO(z.read(files[0]).decode()), sep=";", header=None, names=["year", "mm", "gap", "flag"])
            a = a[(a.mm > 0) & a.year.between(*GAUGE_YEARS)]
            g = g[(g.u < GAUGE_MAX_SD_M) & (g.dist < GAUGE_MAX_LINK_M) & g.h.notna()]
            if len(a) < GAUGE_MIN_YEARS or g.empty or g.h.max() - g.h.min() >= GAUGE_MAX_SPREAD_M:
                continue
            middle = sum(GAUGE_YEARS) / 2 + 0.5
            height = (g.h - g.rate.fillna(0.0) / 1000 * (g.epoch - middle)).median()
            s = stations.loc[gid]
            rows.append((gid, str(s["name"]).strip(), s.lat, s.lon, height + a.mm.mean() / 1000))
    d = pd.DataFrame(rows, columns=["id", "name", "lat", "lon", "msl_ellipsoidal_m"])
    d["msl_egm2008_m"] = d.msl_ellipsoidal_m - inp.egm2008(d.lat, d.lon)
    d["mdt"], d["mdt_km"] = inp.nearest_mdt(d.lat, d.lon)
    d = d[(d.mdt_km < GAUGE_MAX_KM) & ((d.mdt - d.msl_egm2008_m).abs() < 2.5)].reset_index(drop=True)
    d["region"] = region_of(d.lat.to_numpy(), d.lon.to_numpy())
    d["as released"] = d.mdt - d.msl_egm2008_m
    for option in OPTIONS:
        d[option] = d.mdt + inp.shift(d.lat) - inp.offset(option, d.lat, d.lon) - d.msl_egm2008_m
    return d


def gauge_table(d: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
    rows = []
    for o in ("as released", *OPTIONS):
        e = d[o].to_numpy()
        near = np.abs(e) < 1.0
        slope = np.array([np.polyfit(p2(d.lat.to_numpy()[i][near[i]]), e[i][near[i]], 1)[0] for i in draws])
        rows.append({"option": o, "n": len(d), "median_m": np.median(e), "sd_m": mad_sd(e),
                     "sd_lo": np.percentile([mad_sd(e[i]) for i in draws], 2.5),
                     "sd_hi": np.percentile([mad_sd(e[i]) for i in draws], 97.5),
                     "p2_slope_m": np.polyfit(p2(d.lat.to_numpy()[near]), e[near], 1)[0],
                     "p2_slope_lo": np.percentile(slope, 2.5), "p2_slope_hi": np.percentile(slope, 97.5)})
    a, b = d[OPTIONS[0]].to_numpy(), d[USED].to_numpy()
    change = [mad_sd(b[i]) - mad_sd(a[i]) for i in draws]
    rows.append({"option": f"{USED} minus EGM2008", "sd_m": mad_sd(b) - mad_sd(a), "sd_lo": np.percentile(change, 2.5),
                 "sd_hi": np.percentile(change, 97.5)})
    return pd.DataFrame(rows)


def icesat2_land(inp: Inputs, d: pd.DataFrame) -> pd.DataFrame:
    """Return per site: DeltaDTM + EGM2008 minus ICESat-2 ground (m) and the sea level errors of the coast within.

    The land leg has no sea surface in it and the sea leg no DEM; both are in DeltaDTM's frame.
    DeltaDTM was calibrated with ICESat-2, so the land leg tests its reference, not its accuracy.
    """
    points = pd.read_csv(inp.work / "icesat2_ground.csv")
    rows = []
    with _from_share(rasterio.open, inp.path["deltadtm"]) as dtm:  # grid and nodata only; _read_window reads the pixels
        for name, lon, lat in SITES:
            p = points[points.site == name]
            h = ICESAT2_HALF_DEG
            window = rasterio.windows.from_bounds(lon - h, lat - h, lon + h, lat + h, dtm.transform).round_offsets().round_lengths()
            z = _from_share(_read_window, inp.path["deltadtm"], window)
            bad = (z == dtm.nodata) | ~np.isfinite(z)
            filled = np.where(bad, 1e6, z)
            flat = ((maximum_filter(filled, 5) - minimum_filter(filled, 5)) < DTM_FLAT_M) & (z > DTM_LAND_M[0]) & (z < DTM_LAND_M[1])
            col, row = ~dtm.window_transform(window) * (p.lon.to_numpy(), p.lat.to_numpy())
            r, c = np.floor(row).astype(int), np.floor(col).astype(int)
            inside = (r >= 0) & (c >= 0) & (r < z.shape[0]) & (c < z.shape[1])
            inside[inside] &= flat[r[inside], c[inside]]
            r, c, p = r[inside], c[inside], p[inside]
            land = z[r, c] + inp.egm2008(p.lat, p.lon) - p.height_m.to_numpy()
            land = land[np.abs(land) < MAX_ABS_M]
            near = d[(d.lat.sub(lat).abs() < h) & (d.lon.sub(lon).abs() < h)]
            rows.append({"site": name, "lon": lon, "lat": lat, "n_land": len(land), "n_coast": len(near),
                         "land_m": np.median(land) if len(land) >= ICESAT2_MIN_POINTS else np.nan,
                         "land_sd_m": mad_sd(land) if len(land) >= ICESAT2_MIN_POINTS else np.nan,
                         "as released": near["as released"].median(), **{o: near[o].median() for o in OPTIONS}})
    out = pd.DataFrame(rows)
    out["region"] = region_of(out.lat.to_numpy(), out.lon.to_numpy())
    return out


def icesat2_table(s: pd.DataFrame) -> pd.DataFrame:
    """Summarise the sites by region: land leg, sea leg and land height above sea level (land - sea) error (m)."""
    rows = []
    for name, g in [("all", s), *s.groupby("region")]:
        row = {"region": name, "sites": len(g), "land_median_m": g.land_m.median(), "land_sd_of_sites_m": mad_sd(g.land_m.dropna())}
        for o in ("as released", USED):
            row[f"sea {o} median_m"] = g[o].median()
            row[f"land above sea, {o} median_m"] = (g.land_m - g[o]).median()
        rows.append(row)
    return pd.DataFrame(rows)


def us_land(inp: Inputs) -> pd.DataFrame:
    """Return land height above mean sea level, pipeline minus lidar / gauge (m), median per US gauge and option."""
    d = pd.read_csv(inp.work / "us_land.csv", dtype={"gauge": str})
    d["mdt"], km = inp.nearest_mdt(d.lat, d.lon)
    d = d[d.lidar_navd88_m.notna() & (km < US_MDT_MAX_DEG * 111) & ((d.deltadtm_m - d.lidar_navd88_m).abs() < MAX_ABS_M)].copy()
    truth = d.lidar_navd88_m - d.msl_navd88_m - MSL_EPOCH_SHIFT_M
    for option in OPTIONS:
        d[option] = d.deltadtm_m + inp.offset(option, d.lat, d.lon) - d.mdt - inp.shift(d.lat) - truth
    return d.groupby("gauge")[list(OPTIONS)].median()


def england_land(inp: Inputs, g: pd.DataFrame) -> pd.DataFrame:
    """Return land height above mean sea level, pipeline minus EA lidar / gauges (m), median per sampled tile."""
    fine = _from_share(gpd.read_file, Path(inp.config["paths"]["processed_inputs_dir"])
                       / "mask/validation/england_fine_tiles_all_england.gpkg")
    tiles = list(fine.tile_id)
    random.Random(7).shuffle(tiles)
    pyproj.network.set_network_enabled(True)
    odn = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=vgridshift "
        f"+grids={OSGM15} +multiplier=1 +step +proj=unitconvert +xy_in=rad +xy_out=deg")
    u = g[g.lat.between(49.8, 56) & g.lon.between(-6.5, 2)].copy()
    u["msl_odn_m"] = u.msl_ellipsoidal_m - odn.transform(u.lon.to_numpy(), u.lat.to_numpy(), np.zeros(len(u)))[2]
    u = u[np.isfinite(u.msl_odn_m)]
    inputs = inp.root / "england_local_input/all_england/model_outputs"
    rows = []
    for tile in tiles[:ENGLAND_TILES]:
        folder = inputs / str(tile) / "inputs"
        if not _listed(inputs, f"{tile}/inputs/dem.tif"):
            continue
        f = ENGLAND_COARSEN
        dem, transform, crs = _from_share(_read_band, folder / "dem.tif", f)
        lidar, transform = decode_dem_cm(dem), transform * rasterio.Affine.scale(f)
        mask = _from_share(_read_band, folder / "mask.tif", f)[0]
        delta = _from_share(_warp, inp.path["deltadtm"], lidar.shape, np.float32, np.nan, dst_transform=transform,
                            dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        gy, gx = np.gradient(lidar)
        flat = ((mask == 0) & np.isfinite(delta) & (lidar > ENGLAND_LAND_M[0]) & (lidar < ENGLAND_LAND_M[1])
                & (np.abs(gx) + np.abs(gy) < 0.3) & (np.abs(lidar - delta) < MAX_ABS_M))
        if flat.sum() < 400:
            continue
        (lon,), (lat,) = rasterio.warp.transform(crs, "EPSG:4326", [transform.c + transform.a * lidar.shape[1] / 2],
                                                 [transform.f + transform.e * lidar.shape[0] / 2])
        grass = flat & _worldcover(inp, lat, lon, lidar.shape, transform, crs)
        use = grass if grass.sum() > 300 else flat
        w = 1 / ((lat - u.lat) ** 2 + ((lon - u.lon) * 0.6) ** 2)
        rows.append({"tile": tile, "lat": lat, "lon": lon, "dtm_minus_lidar_m": np.median((delta - lidar)[use]),
                     "msl_odn_m": (w * u.msl_odn_m).sum() / w.sum()})
    d = pd.DataFrame(rows)
    d["mdt"], _ = inp.nearest_mdt(d.lat, d.lon)
    for option in OPTIONS:
        d[option] = (d.dtm_minus_lidar_m + inp.offset(option, d.lat, d.lon) - d.mdt - inp.shift(d.lat) + d.msl_odn_m)
    return d


def _worldcover(inp: Inputs, lat: float, lon: float, shape, transform, crs) -> np.ndarray:
    south, west = int(np.floor(lat / 3) * 3), int(np.floor(lon / 3) * 3)
    name = f"N{south:02d}{'W' if west < 0 else 'E'}{abs(west):03d}"
    relative = f"inputs/ESA_worldcover/ESA_WorldCover_10m_2021_v200_{name}_Map.tif"
    classes = np.zeros(shape, np.uint8)
    if _listed(inp.root, relative):
        classes = _from_share(_warp, inp.root / relative, shape, np.uint8, 0, dst_transform=transform, dst_crs=crs,
                              resampling=Resampling.nearest)
    return np.isin(classes, GRASS_CROP)


def formal_errors(inp: Inputs) -> pd.DataFrame:
    """Return the models' published formal geoid error per degree and cumulative (m)."""
    out = pd.DataFrame({"degree": np.arange(301)})
    for key in ("goco06s", "egm2008_geoid"):
        variance = _from_share(_degree_variance, inp.path[key])
        out[f"{key}_m"] = EGM2008_RADIUS_M * np.sqrt(variance)
        out[f"{key}_cumulative_m"] = EGM2008_RADIUS_M * np.sqrt(np.cumsum(np.where(np.arange(301) >= 2, variance, 0.0)))
    return out


def truncated_errors(inp: Inputs, d: pd.DataFrame) -> pd.DataFrame:
    """Return the error of sea level (m) at the points of `d` with geoids cut at each degree of TRUNCATIONS.

    The error is MDT + shift + N - measured height of the sea above the ellipsoid; EGM2008 cancels. Columns (series, degree). "goco_xgm" takes GOCO06s to the degree and XGM2019e above it.
    """
    full = inp.truncated_geoid("xgm2019e", XGM_MAX_DEGREE, d.lat, d.lon)
    out = {("egm", XGM_MAX_DEGREE): d[OPTIONS[0]]}
    for degree in TRUNCATIONS:
        xgm = inp.truncated_geoid("xgm2019e", degree, d.lat, d.lon)
        out["xgm", degree] = d[USED] + (xgm - full)
        if degree <= GOCO_MAX_DEGREE:
            goco = inp.truncated_geoid("goco06s", degree, d.lat, d.lon)
            out["goco", degree] = d[USED] + (goco - full)
            out["goco_xgm", degree] = d[USED] + (goco - xgm)
    return pd.DataFrame(out)


def truncation_table(errors: pd.DataFrame, d: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Return the scatter (m) per series and degree with its 95 % block bootstrap interval."""
    blocks = (np.floor(d.lat / BLOCK_DEG) * 1000 + np.floor(d.lon / BLOCK_DEG)).to_numpy()
    members = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(BOOTSTRAPS)]
    rows = []
    for (series, degree), e in errors.items():
        e = e.to_numpy()
        lo, hi = np.percentile([mad_sd(e[i]) for i in draws], [2.5, 97.5])
        rows.append({"reference": reference, "series": series, "degree": degree, "n": len(e), "median_m": np.median(e),
                     "sd_m": mad_sd(e), "sd_lo": lo, "sd_hi": hi, "share>0.5m": float((np.abs(e) > 0.5).mean())})
    return pd.DataFrame(rows)


def published_comparison(inp: Inputs, d: pd.DataFrame, errors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare sea level from the conversion of Seeger & Minderhoud (2026) with theirs and with the measured one.

    Theirs is MDT + N_GOCO06s (degree 300) - N_EGM2008 (degree 2190), the MDT's conventions not converted (their
    addendum). Returns the levels (m, mean and standard deviation) per region, and the errors (m) at all stations.
    """
    shift = inp.shift(d.lat)
    theirs = errors["goco", GOCO_MAX_DEGREE] + d.truth - shift
    levels = {"measured": d.truth, "MDT alone": d.mdt, "their formula": theirs,
              "both geoids to 300": d.mdt - inp.offset("GOCO06s, degree 300", d.lat, d.lon), "with conversion": theirs + shift,
              "XGM2019e, no conversion": d[USED] + d.truth - shift, "XGM2019e, as used": d[USED] + d.truth}
    regions = []
    for name, ((la0, la1, lo0, lo1), mean, sd) in PUBLISHED_LEVELS.items():
        inside = ((d.lat > la0) & (d.lat < la1) & (d.lon > lo0) & (d.lon < lo1)).to_numpy()
        row = {"region": name, "n": int(inside.sum()), "published | mean": mean, "published | sd": sd}
        for key, level in levels.items():
            row |= {f"{key} | mean": level[inside].mean(), f"{key} | sd": level[inside].std()}
        regions.append(row)
    rows = []
    for key, level in levels.items():
        e = level - d.truth
        rows.append({"sea level": key, "level_mean_m": level.mean(), "error_mean_m": e.mean(), "error_sd_m": e.std(),
                     "error_robust_sd_m": mad_sd(e), "share>0.5m": float((e.abs() > 0.5).mean())})
    return pd.DataFrame(regions), pd.DataFrame(rows)


def transect(inp: Inputs) -> pd.DataFrame:
    """Return measured and computed sea level above EGM2008 (m) along TRANSECT, over water."""
    (lo0, la0), (lo1, la1) = TRANSECT
    geod = pyproj.Geod(ellps="WGS84")
    length_km = geod.inv(lo0, la0, lo1, la1)[2] / 1000
    n = int(length_km / 2) + 1
    f = np.linspace(0, 1, n)
    d = pd.DataFrame({"lat": la0 + f * (la1 - la0), "lon": lo0 + f * (lo1 - lo0), "km": f * length_km})
    d["mdt"], far = inp.nearest_mdt(d.lat, d.lon)
    d["measured_m"] = inp.sea_level(d.lat, d.lon)
    level = d.mdt + inp.shift(d.lat)
    d["xgm_m"] = level - inp.offset(USED, d.lat, d.lon)
    d["goco_m"] = d.xgm_m + (inp.truncated_geoid("goco06s", GOCO_MAX_DEGREE, d.lat, d.lon)
                             - inp.truncated_geoid("xgm2019e", XGM_MAX_DEGREE, d.lat, d.lon))
    d.loc[far > 15.0, ["measured_m", "xgm_m", "goco_m"]] = np.nan
    return d


# ── figures ───────────────────────────────────────────────────────────────────


def _figure(height_mm: float):
    return plt.figure(figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, height_mm / MM_PER_INCH))


def _legend_above(ax) -> None:
    # Right of the panel letter, outside the data.
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0.99), ncol=2, fontsize=7, columnspacing=1.0,
              handletextpad=0.2, borderaxespad=0.2)


def figure_candidates(c: pd.DataFrame, dest: Path) -> None:
    c = c[c.geoid == "GOCO06s, degree 300"]
    tides = (("mean_tide", "#0072B2", "o", "mean tide"), ("zero_tide", "#E69F00", "s", "zero tide"), ("tide_free", "#000000", "D", "tide free"))
    order = [n for n, _ in POTENTIALS]
    order = sorted(order, key=lambda n: c.loc[c["level surface"] == n, "rms_m"].min())
    fig = _figure(65)
    ax = fig.subplots()
    for y, name in enumerate(order):
        part = c[c["level surface"] == name].set_index("tide system")
        for tide, color, marker, label in tides:
            ax.plot(part.loc[tide, "rms_m"], y, color=color, marker=marker, markersize=5, linestyle="none", label=label if y == 0 else None)
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="Misfit of the producer's geoid to the candidate conventions (m, rms)", xlim=(0, 0.85), ylim=(len(order) - 0.5, -0.5))
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    style_axes_muted(ax)
    ax.grid(False, axis="y")
    path = dest / "vertical_datum_candidates.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        "The geoid the MDT was made with is GOCO06s at the TOPEX/Poseidon ellipsoid's level surface in the mean-tide system; "
        f"every other combination misses it by {c.rms_m.nsmallest(2).iloc[1]:.2f} m or more (it: {c.rms_m.min():.3f} m).",
        "",
        "CNES-CLS22 mean sea surface minus CNES-CLS22 MDT (the geoid the producer subtracted) against GOCO06s in the "
        "conventions of each candidate: rows, level surface (potential W0); markers, permanent-tide system. Root mean "
        "square over the open ocean (more than 200 km offshore, within 60 degrees of the equator, smoothed over about "
        "150 km). No other sea surface, gauge or land data enters.",
    ])


def figure_candidate_maps(inp: Inputs, producer: xr.DataArray, c: pd.DataFrame, dest: Path) -> None:
    cases = (("T/P ellipsoid", "mean_tide", "T/P surface, mean tide"), ("T/P ellipsoid", "tide_free", "T/P surface, tide free"),
             ("EGM2008 grid", "mean_tide", "EGM2008 surface, mean tide"), ("EGM2008 grid", "tide_free", "EGM2008 surface, tide free"))
    potential = dict(POTENTIALS)
    rms = c[c.geoid == "GOCO06s, degree 300"].set_index(["level surface", "tide system"]).rms_m
    fig = _figure(118)
    mesh = None
    for (surface, tide, label), place, letter in zip(cases, ([0.01, 0.56, 0.47, 0.38], [0.51, 0.56, 0.47, 0.38], [0.01, 0.13, 0.47, 0.38],
                                                             [0.51, 0.13, 0.47, 0.38]), "abcd"):
        ax = fig.add_axes(place, projection=ccrs.EqualEarth())
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
        height = mdt_convention_shift(producer.lat.values, reference_potential_m2_s2=potential[surface] or inp.potential,
                                      tide_system=tide)
        mesh = ax.pcolormesh(producer.lon, producer.lat, producer.values - height[:, None], cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                             transform=ccrs.PlateCarree(), rasterized=True, zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor=MUTED, zorder=2)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, letter, fontsize=9, label=label)
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.25, 0.075, 0.5, 0.016]), orientation="horizontal", extend="both",
                      ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.set_label("Producer's geoid minus GOCO06s in the candidate conventions (m)")
    path = dest / "vertical_datum_candidate_maps.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        "Only the TOPEX/Poseidon level surface with the mean-tide system leaves nothing of the geoid the MDT's producer "
        "subtracted; the DEM's conventions, assumed when the MDT is used as released, leave 0.17 m at the equator to 0.46 m at 60 degrees.",
        "",
        "CNES-CLS22 mean sea surface minus CNES-CLS22 MDT (the producer's geoid) minus GOCO06s in the conventions of the panel, "
        "smoothed over about 150 km. " + " ".join(
            f"({k}) {label}: rms {rms[(surface, tide)]:.3f} m." for k, (surface, tide, label) in zip("abcd", cases))
        + " (rms over the open ocean, more than 200 km offshore, within 60 degrees of the equator.) (b) wrong tide system: a "
        "pattern with latitude; (c) wrong level surface: one offset everywhere; (d) both wrong. Red: the producer's geoid "
        "is higher. Departures along coasts and at high latitudes are where the MDT was filtered or the sea surface is "
        "uncertain. Equal Earth projection; land in grey.",
    ])


def figure_coast_errors(t: pd.DataFrame, dest: Path) -> None:
    t = t.set_index("region")
    rows = ["all", *sorted((r for r in t.index if r not in ("all", "other")), key=lambda r: -t.loc[r, f"{USED} | sd"])]
    fig = _figure(125)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.08})
    panels = ((("as released", "MDT as released"), (USED, "as used")), ((OPTIONS[0], "EGM2008"), (USED, "XGM2019e")))
    for ax, series, measure in zip(axes, panels, ("median", "sd")):
        for y, region in enumerate(rows):
            values = [float(t.loc[region, f"{option} | {measure}"]) for option, _ in series]
            ax.plot(values, [y, y], color="0.85", linewidth=1.5, zorder=1)
            for (option, label), value in zip(series, values):
                color, marker = VERTICAL_REFERENCE_STYLES[option]
                ax.plot(value, y, color=color, marker=marker, markersize=5, linestyle="none", label=label if y == 0 else None, zorder=2)
        _legend_above(ax)
        style_axes_muted(ax)
        ax.grid(False, axis="y")
    axes[0].axvline(0, color=MUTED, linewidth=0.6)
    axes[0].set_yticks(range(len(rows)), rows)
    axes[0].set(xlabel="Median error of sea level (m)", xlim=(-0.15, 0.55), ylim=(len(rows) - 0.4, -0.6))
    axes[1].set(xlabel="Scatter of sea level (m)", xlim=(0.0, 0.4))
    for ax, letter in zip(axes, "ab"):
        panel_letters(ax, letter, fontsize=9)
    path = dest / "vertical_datum_coast_errors.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        "Along the coast, the bias of sea level disappears after the conversion in every region, and XGM2019e leaves the smaller "
        "scatter wherever surface gravity is sparse.",
        "",
        "Sea level in the DEM's datum minus (CNES-CLS22 mean sea surface minus EGM2008) at the coastal stations per region. (a) Median "
        "error: orange squares, MDT as released without geoid conversion; blue circles, converted MDT with the XGM2019e "
        "offset. (b) Robust standard deviation with the MDT's conventions converted: black diamonds, elevation left on EGM2008; blue "
        "circles, on XGM2019e. The MDT was made from this sea surface, so the coast is not an independent check of the MDT; the "
        "tide gauges are. Regions ordered by scatter.",
    ])


def figure_conventions(fits: pd.DataFrame, zonal: pd.DataFrame, g: pd.DataFrame, dest: Path) -> None:
    fig = _figure(75)
    ax, bx = fig.subplots(1, 2, gridspec_kw={"wspace": 0.62})
    pred = fits.set_index("ocean").loc["predicted"]
    ax.fill_between(zonal.lat, zonal.mean_m - zonal.sd_m, zonal.mean_m + zonal.sd_m, color="0.8", linewidth=0)
    ax.plot(zonal.lat, zonal.mean_m, color="0.2", marker="o", markersize=2.5, linestyle="none", label="measured")
    lat = np.linspace(-60, 60, 121)
    ax.plot(lat, pred.constant_m + pred.p2_m * p2(lat), color=VERTICAL_REFERENCE_STYLES[USED][0], label="predicted")
    ax.axhline(pred.constant_m, color=VERTICAL_REFERENCE_STYLES[USED][0], linestyle="--", label="level surface only")
    ax.set(xlabel="Latitude (°)", ylabel="MDT minus sea level above EGM2008 (m)", xlim=(-60, 60), ylim=(0.0, 0.6),
           xticks=range(-60, 61, 20))
    ax.legend(frameon=False, loc="upper center", fontsize=7)
    style_axes_muted(ax)
    order = [r for r, n in g.region.value_counts().items() if n >= 3 and r != "other"]
    rows = [("all gauges", g), *[(r, g[g.region == r]) for r in order]]
    for y, (_, part) in enumerate(rows):
        for option, dy in (("as released", -0.14), (USED, 0.14)):
            color, marker = VERTICAL_REFERENCE_STYLES[option]
            lo, mid, hi = np.percentile(part[option], [25, 50, 75])
            bx.plot([lo, hi], [y + dy] * 2, color=color, linewidth=1.5)
            bx.plot(mid, y + dy, color=color, marker=marker, markersize=4, linestyle="none",
                    label={"as released": "MDT as released", USED: "as used"}[option] if y == 0 else None)
    bx.axvline(0, color=MUTED, linewidth=0.6)
    bx.set_yticks(range(len(rows)), [f"{n} ({len(p)})" for n, p in rows])
    bx.set(xlabel="Sea level minus gauge (m)", ylim=(len(rows) - 0.4, -0.6), xlim=(-0.4, 0.8))
    _legend_above(bx)
    style_axes_muted(bx)
    bx.grid(False, axis="y")
    panel_letters(ax, "a", fontsize=9)
    panel_letters(bx, "b", fontsize=9)
    path = dest / "vertical_datum_conventions.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        "The MDT's level surface and permanent-tide system explain its offset from the DEM's datum, and converting "
        "them removes the bias at independent tide gauges.",
        "",
        "(a) CNES-CLS22 MDT minus (CNES-CLS22 mean sea surface minus EGM2008) over the open ocean (more than "
        f"{OCEAN_MIN_COAST_KM:.0f} km offshore, smoothed over about 150 km): means per 2 degrees of latitude "
        "(dots) and +-1 standard deviation over the cells of the band (grey). Solid line: predicted from published constants (level "
        "surface and tide term); dashed line: the level surface alone. Nothing is fitted.",
        "(b) Sea level in the DEM's datum minus mean sea level measured at GNSS-tied PSMSL gauges (1993-2012), median "
        "(marker) and quartiles (line); number of gauges in brackets. Orange squares: MDT as released, no geoid "
        "conversion; blue circles: converted MDT with the XGM2019e offset.",
    ])


def figure_misalignment(grid: xr.Dataset, d: pd.DataFrame, dest: Path) -> None:
    fig = _figure(128)
    projection, pc = ccrs.EqualEarth(), ccrs.PlateCarree()
    residual = grid.measured_m - grid.predicted_m
    fields = ((grid.measured_m, "viridis", 0.1, 0.5), (grid.predicted_m.where(np.isfinite(grid.measured_m)), "viridis", 0.1, 0.5),
              (residual, "RdBu_r", -0.2, 0.2))
    places = ([0.01, 0.55, 0.47, 0.4], [0.51, 0.55, 0.47, 0.4], [0.01, 0.08, 0.47, 0.4])
    bars = (([0.13, 0.545, 0.73, 0.014], "Height of the DEM's zero above the MDT's zero (m)", (0.1, 0.2, 0.3, 0.4, 0.5), "both"),
            None, ([0.06, 0.06, 0.37, 0.014], "Measured minus predicted (m)", (-0.2, -0.1, 0, 0.1, 0.2), "both"))
    for (field, cmap, lo, hi), place, bar, letter in zip(fields, places, bars, "abc"):
        ax = fig.add_axes(place, projection=projection)
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
        mesh = ax.pcolormesh(grid.lon, grid.lat, field, cmap=cmap, vmin=lo, vmax=hi, transform=pc, rasterized=True, zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor=MUTED, zorder=2)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, letter, fontsize=9)
        if bar is not None:
            cb = fig.colorbar(mesh, cax=fig.add_axes(bar[0]), orientation="horizontal", extend=bar[3], ticks=bar[2])
            cb.set_label(bar[1])
    ax = fig.add_axes([0.60, 0.11, 0.38, 0.33])
    used_color = VERTICAL_REFERENCE_STYLES[USED][0]
    wrong_color = VERTICAL_REFERENCE_STYLES["as released"][0]
    for x, (_, lon, lat) in enumerate(EXAMPLES):
        near = d[(d.lat.sub(lat).abs() < ICESAT2_HALF_DEG) & (d.lon.sub(lon).abs() < ICESAT2_HALF_DEG)]
        mdt, truth = near.mdt.median(), near.truth.median()
        zero = (near[USED] - near["as released"]).median()
        ax.plot([x - 0.3, x + 0.3], [0, 0], color="0.2", linewidth=1.5, label="DEM's zero" if x == 0 else None)
        ax.plot([x - 0.3, x + 0.3], [zero, zero], color=used_color, linewidth=1.5, linestyle="--",
                label="MDT's zero" if x == 0 else None)
        for dx, start, color in ((-0.12, 0.0, wrong_color), (0.12, zero, used_color)):
            ax.annotate("", (x + dx, start + mdt), (x + dx, start),
                        arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0})
        ax.plot(x, truth, color="0.2", marker="D", markersize=4, linestyle="none", label="sea level measured" if x == 0 else None)
    ax.plot([], [], color=wrong_color, label="MDT from the DEM's zero")
    ax.plot([], [], color=used_color, label="MDT from its own zero")
    ax.set_xticks(range(len(EXAMPLES)), [e[0] for e in EXAMPLES])
    ax.set(ylabel="Height above the DEM's zero (m)", ylim=(-0.6, 2.8), yticks=(-0.5, 0, 0.5, 1, 1.5), xlim=(-0.6, len(EXAMPLES) - 0.4))
    ax.legend(frameon=False, loc="upper right", fontsize=7, ncol=1, handlelength=1.4, labelspacing=0.25)
    style_axes_muted(ax)
    ax.grid(False, axis="x")
    panel_letters(ax, "d", fontsize=9)
    path = dest / "vertical_datum_misalignment.png"
    save_figure(fig, path)
    plt.close(fig)
    inside = residual.where(grid.in_fit)
    write_caption(path, [
        "The zero from which the MDT counts lies 0.17 m (equator) to 0.46 m (60 degrees) below the DEM's zero, all over "
        "the world, and published constants predict it: nothing regional and nothing fitted is in the correction.",
        "",
        "(a) Measured misalignment at every ocean cell of the CNES-CLS22 MDT: MDT minus (CNES-CLS22 mean sea surface, from "
        "which the MDT was made, minus EGM2008), smoothed over about 150 km. (b) The same predicted from two conventions: the level surface (the "
        "TOPEX/Poseidon ellipsoid's potential against the EGM2008 grid's: 0.294 m) and the permanent tide (mean tide "
        "against tide free: 0.258 P2(sin latitude) m). (c) Measured minus predicted; standard deviation "
        f"{float(inside.std()):.3f} m over the open ocean (more than {OCEAN_MIN_COAST_KM:.0f} km offshore, within "
        f"{OCEAN_MAX_LAT:.0f} degrees). Departures at coasts are errors of the mean sea surface, the filtered MDT or EGM2008. "
        "(d) Three coasts. Black: the DEM's zero; dashed blue: the zero the MDT counts from (conventions and geoid "
        "shape); arrows: the MDT laid off from the DEM's zero (orange, as released) and from its own (blue, as used); diamond: "
        "measured sea level (mean sea surface minus EGM2008), which is uncertain at the coast: at the Elbe the "
        "Cuxhaven gauge measures 0.14 m below the DEM's zero. Equal Earth projection; land in grey.",
    ])


def figure_maps(d: pd.DataFrame, dest: Path) -> None:
    fig = _figure(195)
    projection = ccrs.EqualEarth()
    axes = [fig.add_axes([0.02, y, 0.96, 0.41], projection=projection) for y in (0.56, 0.12)]
    sc = None
    for ax, option, letter in zip(axes, ("as released", USED), "ab"):
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor=MUTED, zorder=1)
        part = d.iloc[np.argsort(d[option].abs().to_numpy())]
        sc = ax.scatter(part.lon, part.lat, c=part[option], s=2, cmap="RdBu_r", vmin=-0.8, vmax=0.8, linewidths=0,
                        transform=ccrs.PlateCarree(), zorder=2, rasterized=True)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, letter, fontsize=9)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.25, 0.075, 0.5, 0.014]), orientation="horizontal", extend="both",
                      ticks=[-0.8, -0.4, 0, 0.4, 0.8])
    cb.set_label("Sea level minus (mean sea surface minus EGM2008) (m)")
    path = dest / "vertical_datum_coast_maps.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        "Coastal sea level is too high relative to the land almost everywhere with the MDT as released, and centred "
        "on the measured sea surface once the conventions and the geoid are converted.",
        "",
        f"Sea level in the DEM's datum minus (CNES-CLS22 mean sea surface minus EGM2008) at {len(d):,} coastal stations. "
        "Red: too high, blue: too low; departures beyond 0.8 m take the end colours; the largest departures are drawn "
        "on top. (a) MDT as released, no geoid conversion. (b) Converted MDT, XGM2019e offset. Land is grey. The mean "
        "sea surface is unreliable in fjords and narrow straits. Equal Earth projection.",
    ])


def figure_geoids(d: pd.DataFrame, gain: pd.DataFrame, dest: Path) -> None:
    labels = {OPTIONS[0]: "EGM2008 (no conversion)", "GOCO06s, degree 300": "GOCO06s to degree 300, EGM2008 above",
              "XGM2019e, degree 719": "XGM2019e to degree 719, EGM2008 above", USED: "XGM2019e to degree 2190 (used)"}
    shown = list(labels)
    order = d.groupby("region").size()
    regions = [r for r in order[order > 500].index if r != "other"]
    regions = sorted(regions, key=lambda r: mad_sd(d.loc[d.region == r, OPTIONS[0]]))
    rows = [*regions, "all"]
    fig = _figure(105)
    ax = fig.subplots()
    for y, name in enumerate(rows):
        part = d if name == "all" else d[d.region == name]
        values = [mad_sd(part[o]) for o in shown]
        ax.plot([min(values), max(values)], [y, y], color="0.85", linewidth=1.5, zorder=1)
        for option, value in zip(shown, values):
            color, marker = VERTICAL_REFERENCE_STYLES[option]
            ax.plot(value, y, color=color, marker=marker, markersize=4.5, linestyle="none", zorder=2,
                    label=labels[option] if y == 0 else None)
    ax.set_yticks(range(len(rows)), rows)
    ax.set(xlabel="Scatter of coastal sea level (m, robust standard deviation)", xlim=(0, 0.5))
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    style_axes_muted(ax)
    ax.grid(False, axis="y")
    gain = gain[gain.region.isin(regions)]
    worse = gain[gain.sd_used_m > gain.sd_egm2008_m]
    exceptions = "; ".join(
        f"{r.region} {r.sd_used_m:.3f} against {r.sd_egm2008_m:.3f} m, change {r.change_lo:+.3f}..{r.change_hi:+.3f} m" for r in worse.itertuples())
    path = dest / "vertical_datum_geoids.png"
    save_figure(fig, path)
    plt.close(fig)
    write_caption(path, [
        f"Converting the elevation to XGM2019e (degree 2190) gives less scatter of coastal sea level than EGM2008 in {len(gain) - len(worse)} of "
        f"{len(gain)} regions" + (f" (exception: {exceptions}, 95 %)" if len(worse) else "") + "; GOCO06s to degree 300 with EGM2008 above is worse than no conversion almost everywhere.",
        "",
        "Robust standard deviation (1.4826 x median absolute deviation) of sea level in the DEM's datum minus (CNES-CLS22 mean "
        "sea surface minus EGM2008) per region, for the geoid the elevation is converted to; the MDT's conventions are "
        "converted in all. Above a model's degree the elevation keeps EGM2008 (GOCO06s with nothing above degree 300: "
        "vertical_datum_short_wavelengths). XGM2019e to degree 719 scatters less than to 2190 in some regions and more in others. Regions ordered by their scatter without conversion. The uncertainty of the change from "
        "EGM2008 to XGM2019e is in coast_gain_bootstrap.csv (95 % block bootstrap).",
    ])


def figure_short_wavelengths(inp: Inputs, d: pd.DataFrame, errors: pd.DataFrame, t: pd.DataFrame, dest: Path) -> None:
    goco, xgm = VERTICAL_REFERENCE_STYLES["GOCO06s, degree 300"], VERTICAL_REFERENCE_STYLES[USED]
    fig = _figure(182)
    pc = ccrs.PlateCarree()
    half = 0.05
    lat, lon = np.arange(90 - half, -90, -2 * half), np.arange(-180 + half, 180, 2 * half)
    points = [x.ravel() for x in np.meshgrid(lat, lon, indexing="ij")]
    difference = (inp.truncated_geoid("xgm2019e", XGM_MAX_DEGREE, *points)
                  - inp.truncated_geoid("goco06s", GOCO_MAX_DEGREE, *points)).reshape(len(lat), len(lon))
    k = round(SCATTER_CELL_DEG / (2 * half))
    rms = np.sqrt((difference**2).reshape(len(lat) // k, k, len(lon) // k, k).mean(axis=(1, 3)))
    bounds = [0, 0.1, 0.2, 0.3, 0.5, 0.8]
    maps = {}
    for letter, place in (("a", [0.01, 0.715, 0.47, 0.25]), ("c", [0.01, 0.375, 0.47, 0.24]), ("d", [0.51, 0.375, 0.47, 0.24])):
        ax = maps[letter] = fig.add_axes(place, projection=ccrs.EqualEarth())
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor=MUTED, zorder=3 if letter == "a" else 1)
        ax.spines["geo"].set_edgecolor(MUTED)

    def discrete(name: str):
        cmap = plt.get_cmap(name)
        return cmap, matplotlib.colors.BoundaryNorm(bounds, cmap.N, extend="max")

    edges = np.arange(-180, 181, SCATTER_CELL_DEG), np.arange(90, -91, -SCATTER_CELL_DEG)
    cmap, norm = discrete("Purples")
    mesh = maps["a"].pcolormesh(*edges, rms, cmap=cmap, norm=norm, transform=pc, rasterized=True, zorder=2)
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.06, 0.712, 0.37, 0.011]), orientation="horizontal", ticks=bounds)
    cb.set_label("XGM2019e minus GOCO06s geoid (m, rms)")
    panel_letters(maps["a"], "a", fontsize=9)
    cell = pd.DataFrame({"lat": (np.floor(d.lat / SCATTER_CELL_DEG) + 0.5) * SCATTER_CELL_DEG,
                         "lon": (np.floor(d.lon / SCATTER_CELL_DEG) + 0.5) * SCATTER_CELL_DEG,
                         "c": errors["goco", GOCO_MAX_DEGREE].abs(), "d": errors["xgm", XGM_MAX_DEGREE].abs(), "n": 1})
    cell = cell.groupby(["lat", "lon"]).agg({"c": "median", "d": "median", "n": "sum"}).reset_index()
    cell = cell[cell.n >= SCATTER_CELL_MIN]
    cmap, norm = discrete("Oranges")
    sc = None
    for letter, label in (("c", "GOCO06s, degree 300"), ("d", "XGM2019e, degree 2190")):
        part = cell.sort_values(letter)
        sc = maps[letter].scatter(part.lon, part.lat, c=part[letter], s=7, marker="o", cmap=cmap, norm=norm, linewidths=0.15,
                                  edgecolors="0.4", transform=pc, zorder=2, rasterized=True)
        panel_letters(maps[letter], letter, fontsize=9, label=label)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.3, 0.368, 0.4, 0.011]), orientation="horizontal", ticks=bounds)
    cb.set_label("Computed minus measured sea level (m, median absolute value per cell)")
    line = transect(inp)
    ax = fig.add_axes([0.58, 0.725, 0.39, 0.215])
    ax.plot(line.km, line.goco_m, color=goco[0], linestyle="--", linewidth=1.2, label="MDT + GOCO06s")
    ax.plot(line.km, line.xgm_m, color=xgm[0], linewidth=1.2, label="MDT + XGM2019e")
    ax.plot(line.km, line.measured_m, color="0.1", linestyle=":", linewidth=1.4, label="measured (altimetry)")
    ax.set(xlabel="Distance along the transect (km)", ylabel="Sea level above EGM2008 (m)", xlim=(0, line.km.max()))
    low, high = np.nanmin(line[["goco_m", "xgm_m", "measured_m"]].to_numpy()), np.nanmax(line[["goco_m", "xgm_m", "measured_m"]].to_numpy())
    ax.set_ylim(low - 0.1, high + 0.1)
    _legend_above(ax)
    style_axes_muted(ax)
    panel_letters(ax, "b", fontsize=9)
    styles = {"goco": goco, "goco_xgm": ("#CC79A7", "v"), "xgm": xgm, "egm": VERTICAL_REFERENCE_STYLES[OPTIONS[0]]}
    rows = t.set_index(["reference", "series", "degree"])
    top = 0.1 * np.ceil(max(rows.loc[(r, k, n), "sd_hi"] for r in ("altimetry", "gauges") for k, n, _ in GEOID_ROWS) / 0.1)
    for reference, letter, left in (("altimetry", "e", 0.29), ("gauges", "f", 0.66)):
        ax = fig.add_axes([left, 0.06, 0.32, 0.215])
        for y, (series, degree, _) in enumerate(GEOID_ROWS):
            r = rows.loc[(reference, series, degree)]
            color, marker = styles[series]
            ax.plot([r.sd_lo, r.sd_hi], [y, y], color=color, linewidth=1.5)
            ax.plot(r.sd_m, y, color=color, marker=marker, markersize=5, linestyle="none")
        ax.set_yticks(range(len(GEOID_ROWS)), [label for _, _, label in GEOID_ROWS] if letter == "e" else [])
        ax.set(xlabel="Scatter of sea level (m)", xlim=(0, top), ylim=(len(GEOID_ROWS) - 0.4, -0.6))
        style_axes_muted(ax)
        ax.grid(False, axis="y")
        panel_letters(ax, letter, fontsize=9, label={"altimetry": "Altimetry, coast", "gauges": "Tide gauges"}[reference])
    path = dest / "vertical_datum_short_wavelengths.png"
    save_figure(fig, path)
    plt.close(fig)
    at = t.set_index(["reference", "series", "degree"])
    short = errors["goco", GOCO_MAX_DEGREE] - errors["xgm", XGM_MAX_DEGREE]
    n_gauges = int(at.loc[("gauges", "xgm", XGM_MAX_DEGREE), "n"])

    def sd(reference: str, series: str, degree: int) -> str:
        r = at.loc[(reference, series, degree)]
        return f"{r.sd_m:.2f} m ({r.sd_lo:.2f}-{r.sd_hi:.2f})"

    write_caption(path, [
        "GOCO06s ends at degree 300 (half wavelength 67 km); the sea follows the geoid below it too, so sea level from MDT + GOCO06s "
        f"against a DEM on EGM2008 scatters by {sd('altimetry', 'goco', GOCO_MAX_DEGREE)} along the coast, from MDT + XGM2019e by "
        f"{sd('altimetry', 'xgm', XGM_MAX_DEGREE)}.",
        "",
        "Every panel uses the same MDT (CNES-CLS22, conventions converted); only the geoid added to it changes.",
        "(a) XGM2019e (degree 2190) minus GOCO06s (degree 300), root mean square per 2 degree cell: the geoid that GOCO06s does not "
        f"resolve, and its errors near degree 300; colours end at 0.8 m. Standard deviation (robust) at the {len(d):,} coastal stations {mad_sd(short):.2f} m, 95th percentile of the "
        f"absolute value {np.percentile(short.abs(), 95):.2f} m.",
        "Reference: the measured height of the sea above the ellipsoid, which no geoid enters. Altimetry (b to e): CNES-CLS22 mean sea "
        "surface (satellite orbit minus radar range, 1993-2012). Tide gauges (f): mean sea level 1993-2012 "
        f"with the GNSS height of the gauge, {n_gauges} PSMSL stations. Computed sea level is MDT + conversion + geoid; EGM2008 is subtracted from both "
        "and cancels in the difference.",
        f"(b) Sea level above EGM2008, the DEM's zero, along a straight line over water north of Java ({TRANSECT[0][0]} E {-TRANSECT[0][1]} S to "
        f"{TRANSECT[1][0]} E {-TRANSECT[1][1]} S). Dotted: measured by altimetry; dashed: MDT + GOCO06s; solid: MDT + XGM2019e. "
        f"(c, d) Computed minus measured sea level, median absolute value of the coastal stations per {SCATTER_CELL_DEG} degree cell ({SCATTER_CELL_MIN} or more "
        f"stations), largest on top. Cells over 0.3 m: {(cell.c > 0.3).mean() * 100:.0f} % (c), {(cell.d > 0.3).mean() * 100:.0f} % (d). Stations more than 0.5 m "
        f"off: {at.loc[('altimetry', 'goco', GOCO_MAX_DEGREE), 'share>0.5m'] * 100:.0f} % and {at.loc[('altimetry', 'xgm', XGM_MAX_DEGREE), 'share>0.5m'] * 100:.0f} %.",
        "(e, f) Scatter (robust standard deviation) of computed minus measured sea level for geoids put together from different models per "
        "degree; lines: 95 % block bootstrap (3 degree blocks). Orange triangles: GOCO06s ends at degree 300, nothing above; blue circles: XGM2019e, cut "
        "at degree 300 or complete; pink triangles: GOCO06s up to the degree, XGM2019e above; black diamond: EGM2008 complete, no conversion. "
        "Any model cut at degree 300 scatters, XGM2019e too. Rows 1 and 3 differ only above degree 300, so they show the missing detail; rows 3 and 5 differ "
        "only up to degree 300, so they show GOCO06s' noise, which lies between degrees 200 and 300 (row 4 equals row 5). Other degrees: geoid_truncation.csv.",
        f"Tide gauges: GOCO06s degree 300 {sd('gauges', 'goco', GOCO_MAX_DEGREE)}, XGM2019e {sd('gauges', 'xgm', XGM_MAX_DEGREE)}.",
        "Independence: XGM2019e's short wavelengths over the ocean come from altimetry and the MDT was made from this mean sea surface and "
        "GOCO06s, so altimetry is not a fully independent reference; the tide gauges are. "
        "Equal Earth projection; land in grey.",
    ])


def figure_land_and_sea(s: pd.DataFrame, dest: Path) -> None:
    order = [r for r in s.groupby("region").size().sort_values(ascending=False).index if r != "other"]
    rows = [("all sites", s), *[(r, s[s.region == r]) for r in order]]
    fig = _figure(115)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.12})
    released, used = VERTICAL_REFERENCE_STYLES["as released"], VERTICAL_REFERENCE_STYLES[USED]
    panels = (((None, ("0.2", "D"), "DeltaDTM + EGM2008"),), (("as released", released, "MDT as released"), (USED, used, "as used")))
    for ax, series in zip(axes, panels):
        for y, (_, part) in enumerate(rows):
            for k, (option, (color, marker), label) in enumerate(series):
                v = (part.land_m if option is None else part[option]).dropna()
                if v.empty:
                    continue
                dy = 0.0 if len(series) == 1 else (-0.16, 0.16)[k]
                ax.plot(v, [y + dy] * len(v), color=color, marker=marker, markersize=2, alpha=0.35, linestyle="none")
                ax.plot(v.median(), y + dy, color=color, marker=marker, markersize=5, linestyle="none",
                        label=label if y == 0 else None)
        ax.axvline(0, color=MUTED, linewidth=0.6)
        ax.set(xlim=(-1.0, 1.0), ylim=(len(rows) - 0.4, -0.6), xticks=(-1, -0.5, 0, 0.5, 1))
        if len(series) > 1:
            _legend_above(ax)
        style_axes_muted(ax)
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(rows)), [f"{n} ({len(p)})" for n, p in rows])
    axes[0].set_xlabel("Land minus ICESat-2 ground (m)")
    axes[1].set_xlabel("Sea level minus mean sea surface (m)")
    for ax, letter in zip(axes, "ab"):
        panel_letters(ax, letter, fontsize=9)
    path = dest / "vertical_datum_land_and_sea.png"
    save_figure(fig, path)
    plt.close(fig)
    land = s.land_m.dropna()
    write_caption(path, [
        f"DeltaDTM is in the published EGM2008 frame worldwide (median {land.median():+.2f} m at {len(land)} coastal lowlands), "
        "so the mismatch between land and sea comes from the sea level and is removed by converting it.",
        "",
        "Coastal lowlands in boxes of 1.2 degrees, grouped by region (number of sites in brackets); small markers: sites, "
        "large markers: median of the region. (a) DeltaDTM plus EGM2008 minus the ground heights of ICESat-2 (ATL08 "
        "segments without canopy on flat land of 0.5-6 m, first half of 2020), median per site. DeltaDTM was calibrated with "
        "ICESat-2, so this tests its vertical reference, not its accuracy. (b) Sea level in the DEM's datum minus (CNES-CLS22 "
        "mean sea surface minus EGM2008), median of the coastal stations in the same boxes: orange squares, MDT as "
        "released without geoid conversion; blue circles, converted MDT with the XGM2019e offset.",
    ])


# ── command line ──────────────────────────────────────────────────────────────


def run(inp: Inputs, fig_dir: Path) -> None:
    missing = [n for n in (*URLS, "icesat2_ground.csv", "noaa_datums.json", "us_land.csv") if not (inp.work / n).exists()]
    if missing:
        raise SystemExit(f"missing in {inp.work}: {', '.join(missing)} (run `fetch` first)")
    fig_dir.mkdir(parents=True, exist_ok=True)
    inp.load_surfaces()
    fits, zonal, grid = open_ocean(inp)
    candidates, producer = convention_candidates(inp)
    d = coast(inp)
    g = gauges(inp)
    sites = icesat2_land(inp, d)
    errors = truncated_errors(inp, d)
    truncation = pd.concat([truncation_table(errors, d, "altimetry"), truncation_table(truncated_errors(inp, g), g, "gauges")])
    published, published_errors = published_comparison(inp, d, errors)
    us, england = us_land(inp), england_land(inp, g)
    tables = {"convention_candidates": candidates, "open_ocean_fit": fits, "oceans": ocean_table(grid), "open_ocean_zonal": zonal,
              "coast": coast_table(d), "coast_gain_bootstrap": bootstrap_gain(d), "gauges": g, "gauge_summary": gauge_table(g),
              "formal_errors": formal_errors(inp), "england_land": england, "icesat2_sites": sites,
              "icesat2_summary": icesat2_table(sites), "geoid_truncation": truncation, "published_levels": published,
              "published_errors": published_errors}
    land = [{"area": a, "n": len(t), "option": o, "median_m": t[o].median(), "sd_m": mad_sd(t[o])}
            for a, t in (("USA", us), ("England", england)) for o in OPTIONS]
    tables["land_summary"] = pd.DataFrame(land)
    for name, t in tables.items():
        t.to_csv(inp.work / f"{name}.csv", index=False)
    apply_style()
    figure_conventions(fits, zonal, g, fig_dir)
    figure_candidates(candidates, fig_dir)
    figure_candidate_maps(inp, producer, candidates, fig_dir)
    figure_coast_errors(tables["coast"], fig_dir)
    figure_misalignment(grid, d, fig_dir)
    figure_maps(d, fig_dir)
    figure_geoids(d, tables["coast_gain_bootstrap"], fig_dir)
    figure_short_wavelengths(inp, d, errors, truncation, fig_dir)
    figure_land_and_sea(sites, fig_dir)
    pd.set_option("display.width", 250)
    for name in ("convention_candidates", "open_ocean_fit", "oceans", "gauge_summary", "icesat2_summary", "icesat2_sites", "land_summary", "coast_gain_bootstrap", "geoid_truncation", "published_levels", "published_errors"):
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")
    short = tables["coast"][["region", "n", *[f"{o} | {k}" for o in ("as released", *OPTIONS) for k in ("median", "sd")]]]
    print(f"\ncoast (median, sd per option)\n{short.round(3).to_string(index=False)}")
    cross = tables["formal_errors"]
    worse = cross[(cross.degree >= 30) & (cross.goco06s_m > cross.egm2008_geoid_m)].degree
    print(f"\nGOCO06s' formal error exceeds EGM2008's from degree {int(worse.min())}; tables in {inp.work}, figures in {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "run"])
    parser.add_argument("--config", type=Path, default=REPO / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--work-dir", type=Path, default=REPO / ".cleanup_baseline" / "vertical_datum_check")
    parser.add_argument("--fig-dir", type=Path, help="default: <work-dir>/figures")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    inp = Inputs(args.config, args.work_dir)
    if args.command == "fetch":
        fetch(inp)
    else:
        run(inp, args.fig_dir or args.work_dir / "figures")


if __name__ == "__main__":
    main()
