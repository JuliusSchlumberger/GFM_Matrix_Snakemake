"""Run the flood model per tile; `run_tile_scenario` is the shared entry point.

Used by both run_eikonal.py (Snakemake) and run_eikonal_cli.py (HPC).
"""

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.crs
import rasterio.transform
import rasterio.warp

from boundaries import (
    collect_neighbor_wave_seeds,
    msl_stations,
    scenario_name as make_scenario_name,
    select_scenario_boundaries,
    static_station_levels,
)
from config_utils import path_ready, retry_transient_io
from event_volume import VolumeCap, load_coast_hg
from flood_model import (
    FLOOD_MODELS,
    WATERLEVEL_EPSILON_M,
    coastline_mask,
    effective_dem,
    flood_depth_dense,
    local_msl_grid,
    static_inundation,
    static_level_grid,
)
from hpc_common import _stage_file_locally
from lake_river_surface import lake_river_surface, water_surface
from output_paths import STATIC_EVENT, tile_event_output
from rasters import (
    decode_dem_cm,
    decode_friction_int16,
    decode_waterlevel_cm,
    grid_spacing_m,
    read_lake_river_entry,
    read_lake_river_surface,
    save_waterdepth_raster,
)
from tiles import load_tile_grid, lower_hop_neighbours

logger = logging.getLogger(__name__)


def run_eikonal_python(dem_path: str | Path, mask_path: str | Path, friction_path: str | Path,
                       output_path: str | Path, *args, **kwargs) -> dict:
    """Run `solve_tile`, write its depth to `output_path`, return the diagnostics."""
    waterdepth, diagnostics = solve_tile(dem_path, mask_path, friction_path, *args, **kwargs)
    save_waterdepth_raster(dem_path, waterdepth, output_path)
    return diagnostics


def flooding_solve_settings(flooding_config: dict[str, Any]) -> dict[str, Any]:
    """Return `solve_tile`'s solver settings from `simulation.flooding`."""
    # Indexed, not .get(): every config layers on config.yml, which sets all of these, so a
    # missing key is a broken config, not a reason to default.
    return {
        "k": flooding_config["knn"],
        "idw_power": flooding_config["idw_power"],
        "waterlevel_epsilon_m": flooding_config["waterlevel_epsilon_m"],
        "friction_scale_factor": flooding_config["friction_scale_factor"],
        "volume_cap_config": flooding_config["volume_cap"],
        "model": flooding_config["model"],
        "friction_source": flooding_config["friction_source"],
        "uniform_attenuation_m_per_km": flooding_config["uniform_attenuation_m_per_km"],
        "water_friction": flooding_config["water_friction"],
        "lake_river_surface_settings": flooding_config["lake_river_surface"],
    }


@dataclass(frozen=True)
class TileInputs:
    """A tile's decoded solver inputs, the same for all its scenarios (`load_tile_inputs`)."""

    dem: np.ndarray
    mask: np.ndarray
    friction: np.ndarray
    transform: Any
    crs: Any
    cell_dx_m: float
    cell_dy_m: float
    water_surface_m: np.ndarray


def load_tile_inputs(
    dem_path: str | Path,
    mask_path: str | Path,
    friction_path: str | Path,
    *,
    k: int,
    idw_power: float,
    msl_stations: tuple[np.ndarray, np.ndarray],
    lake_river_surface_path: str | Path,
    lake_river_surface_settings: dict[str, Any],
    friction_scale_factor: float,
    friction_source: str = "landcover",
    uniform_attenuation_m_per_km: float | None = None,
) -> TileInputs:
    """Read and decode a tile's rasters and build its water surface; see `solve_tile`."""
    if friction_source not in FRICTION_SOURCES:
        raise ValueError(f"simulation.flooding.friction_source: {friction_source!r} not in {FRICTION_SOURCES}")
    with retry_transient_io(rasterio.open, dem_path) as src:
        dem = decode_dem_cm(src.read(1))
        transform = src.transform
        crs = src.crs
    cell_dx_m, cell_dy_m = grid_spacing_m(transform, crs, dem.shape[0])
    with retry_transient_io(rasterio.open, mask_path) as src:
        mask = src.read(1)
    if friction_source == "uniform":
        friction = np.full(dem.shape, uniform_attenuation_m_per_km / 1000.0, dtype=np.float32)
    else:
        with retry_transient_io(rasterio.open, friction_path) as src:
            friction = decode_friction_int16(src.read(1)) * np.float32(friction_scale_factor)
    water_surface_m = water_surface(
        local_msl_grid(dem.shape, transform, *msl_stations, k=k, idw_power=idw_power, crs=crs), mask,
        read_lake_river_surface(lake_river_surface_path, lake_river_surface_settings, transform=transform,
                                shape=dem.shape))
    return TileInputs(dem, mask, friction, transform, crs, cell_dx_m, cell_dy_m, water_surface_m)


def solve_tile(
    dem_path: str | Path,
    mask_path: str | Path,
    friction_path: str | Path,
    k: int,
    variable: str,
    *,
    idw_power: float,
    msl_stations: tuple[np.ndarray, np.ndarray],
    lake_river_surface_path: str | Path,
    lake_river_surface_settings: dict[str, Any],
    boundaries: gpd.GeoDataFrame | None = None,
    seed_rows: np.ndarray | None = None,
    seed_cols: np.ndarray | None = None,
    seed_values: np.ndarray | None = None,
    ocean_code: int,
    waterlevel_epsilon_m: float = WATERLEVEL_EPSILON_M,
    friction_scale_factor: float,
    static_stations: tuple[np.ndarray, np.ndarray] | None = None,
    volume_cap_config: dict[str, Any] | None = None,
    return_period: int | None = None,
    hydrograph_path: str | Path | None = None,
    model: str = "eikonal",
    friction_source: str = "landcover",
    uniform_attenuation_m_per_km: float | None = None,
    water_friction: float | None = None,
    tile_inputs: TileInputs | None = None,
    volume_caps: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Run `flood_model.flood_depth_dense` in-process; return (depth m, diagnostics).

    Inputs are int16-encoded on disk (DEM and water levels in cm) and decoded
    to float32 m. Friction is per metre of path: the land-cover rate times
    `friction_scale_factor` (calibrated against SFINCS), or the uniform rate. The solver
    takes the DEM grid's tile-mean cell size in metres (`rasters.grid_spacing_m`), so a
    degree grid's cells are cos(latitude) narrower than tall. Raises MemoryError on OOM.
    `boundaries` are one scenario's stations with int16-cm levels in column `variable`
    (`boundaries.select_scenario_boundaries`).
    `k` and `idw_power` set the station interpolation of the coastline seeds, the static level
    and the local MSL (`msl_stations` from `boundaries.msl_stations`), the ground of ocean cells.
    Lake and river cells stand on the tile's `lake_river_surface_path` (rule
    compute_lake_river_surface), which must have been computed with `lake_river_surface_settings`.
    `static_stations` = (lonlat, level) from `boundaries.static_station_levels`
    switches on two-component SLR propagation, which crosses the land below the static level at
    `water_friction` (n / 100 per metre, `simulation.flooding.water_friction`) times
    `friction_scale_factor`, or at the uniform rate; `volume_cap_config` (`simulation.flooding.volume_cap`)
    with `enabled` switches on correction C (not "bathtub"), which needs `hydrograph_path`
    (`boundaries.storm_tide_hydrograph_path`); `return_period` (years) picks its hydrograph when
    the file holds one per RP.
    `model` is a `flood_model.FLOOD_MODELS` entry. `friction_source` "uniform" replaces the
    land-cover rate by `uniform_attenuation_m_per_km` everywhere (also the straight_line rate).
    `tile_inputs` (`load_tile_inputs` with the same settings) and `volume_caps` (a dict filled
    per return period) let the scenarios of one tile share what does not depend on them;
    flood_depth_dense leaves its input arrays unchanged.
    """
    if tile_inputs is None:
        tile_inputs = load_tile_inputs(
            dem_path, mask_path, friction_path, k=k, idw_power=idw_power, msl_stations=msl_stations,
            lake_river_surface_path=lake_river_surface_path, lake_river_surface_settings=lake_river_surface_settings,
            friction_scale_factor=friction_scale_factor, friction_source=friction_source,
            uniform_attenuation_m_per_km=uniform_attenuation_m_per_km)
    t = tile_inputs
    uniform_m_per_m = None if uniform_attenuation_m_per_km is None else uniform_attenuation_m_per_km / 1000.0

    if boundaries is not None:
        if boundaries.crs is None:
            raise ValueError("solve_tile: boundaries have no CRS")
        boundaries = boundaries.to_crs("EPSG:4326")
        boundaries[variable] = decode_waterlevel_cm(boundaries[variable].to_numpy())

    static_level = water_friction_m_per_m = None
    if static_stations is not None:
        static_level = static_level_grid(t.dem.shape, t.transform, *static_stations, k=k, idw_power=idw_power,
                                         crs=t.crs)
        if friction_source == "uniform":
            water_friction_m_per_m = uniform_m_per_m
        elif water_friction is None:
            raise ValueError("solve_tile: two-component SLR propagation needs water_friction")
        else:
            water_friction_m_per_m = water_friction * friction_scale_factor

    volume_cap = None
    if model != "bathtub" and volume_cap_config is not None and volume_cap_config["enabled"]:
        if hydrograph_path is None:
            raise ValueError("solve_tile: the volume cap needs hydrograph_path")
        if volume_caps is not None and return_period in volume_caps:
            volume_cap = volume_caps[return_period]
        else:
            volume_cap = build_volume_cap(volume_cap_config, hydrograph_path, t.dem.shape, t.transform, t.crs,
                                          return_period)
            if volume_caps is not None:
                volume_caps[return_period] = volume_cap

    waterdepth, diagnostics = flood_depth_dense(
        t.dem, t.mask, t.friction, t.transform,
        boundaries=boundaries,
        seed_rows=seed_rows, seed_cols=seed_cols, seed_values=seed_values,
        cell_dx_m=t.cell_dx_m, cell_dy_m=t.cell_dy_m, k=k, idw_power=idw_power, variable=variable,
        ocean_code=ocean_code,
        waterlevel_epsilon_m=waterlevel_epsilon_m,
        static_level=static_level,
        water_friction_m_per_m=water_friction_m_per_m,
        volume_cap=volume_cap,
        model=model,
        attenuation_m_per_m=uniform_m_per_m,
        crs=t.crs,
        water_surface_m=t.water_surface_m,
    )
    return waterdepth, diagnostics


def compute_tile_lake_river_surface(
    dem_path: str | Path, mask_path: str | Path, msl_stations: tuple[np.ndarray, np.ndarray], *, k: int,
    idw_power: float, settings: dict[str, Any], neighbour_surface_paths: list[str | Path] = (),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute a tile's lake/river ground and distance from the sea (float32 m, NaN elsewhere).

    From its dem.tif and mask.tif, on the local MSL and cell size `solve_tile` uses; `settings` is
    simulation.flooding.lake_river_surface (`lake_river_surface.lake_river_surface`).
    `neighbour_surface_paths` are the lower-hop neighbours' lake_river_surface.tif: a channel crossing
    into the tile from their sea-connected lakes/rivers starts on their surface. Returns (surface, sea
    distance, diagnostics).
    """
    with retry_transient_io(rasterio.open, dem_path) as src:
        dem_cm = src.read(1)
        nodata, transform, crs = src.nodata, src.transform, src.crs
    dem_m = decode_dem_cm(dem_cm)
    if nodata is not None:
        dem_m[dem_cm == nodata] = np.nan
    del dem_cm
    with retry_transient_io(rasterio.open, mask_path) as src:
        mask = src.read(1)
    if mask.shape != dem_m.shape:
        raise ValueError(f"{mask_path} {mask.shape} is not on {dem_path}'s grid {dem_m.shape}")
    entry = {}
    if neighbour_surface_paths:
        entry_m, entry_sea_distance_m = read_lake_river_entry(neighbour_surface_paths, settings, transform=transform,
                                                              shape=dem_m.shape, crs=crs)
        entry = {"entry_m": entry_m, "entry_sea_distance_m": entry_sea_distance_m}
    msl_m = local_msl_grid(dem_m.shape, transform, *msl_stations, k=k, idw_power=idw_power, crs=crs)
    surface, sea_distance, info = lake_river_surface(dem_m, mask, msl_m, *grid_spacing_m(transform, crs, dem_m.shape[0]),
                                                     **settings, **entry)
    return surface.astype(np.float32, copy=False), sea_distance, info


def _tile_hydrographs(path: str | Path, shape: tuple[int, int], transform, crs, return_period: int | None):
    # (station lonlat, series, dt_s, grid crs or None for EPSG:4326) of the stations near the tile.
    xs, ys = rasterio.transform.xy(transform, [0, 0, shape[0] - 1, shape[0] - 1], [0, shape[1] - 1, 0, shape[1] - 1])
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    grid_crs = None if crs is None or rasterio.crs.CRS.from_user_input(crs).to_epsg() == 4326 else crs
    if grid_crs is not None:
        xs, ys = rasterio.warp.transform(grid_crs, "EPSG:4326", xs, ys)
    lonlat, series, dt_s = retry_transient_io(
        load_coast_hg, path, (min(xs), min(ys), max(xs), max(ys)), return_period=return_period,
    )
    return lonlat, series, dt_s, grid_crs


def build_volume_cap(
    volume_cap_config: dict[str, Any], hydrograph_path: str | Path, shape: tuple[int, int], transform, crs=None,
    return_period: int | None = None,
) -> VolumeCap:
    """Build correction C for one tile from `simulation.flooding.volume_cap`.

    `return_period` (years) selects the hydrograph when the file holds one per RP.
    """
    lonlat, series, dt_s, grid_crs = _tile_hydrographs(hydrograph_path, shape, transform, crs, return_period)
    return VolumeCap(lonlat, series, dt_s, velocity_m_s=float(volume_cap_config["velocity_m_s"]), crs=grid_crs)


SLR_PROPAGATION_MODES = ("attenuated", "two_component")
FRICTION_SOURCES = ("landcover", "uniform")


def estimate_eikonal_mem_mb(dem_path: str | Path, mem_estimate_cfg: dict[str, Any]) -> int:
    """Conservative peak-memory estimate (MB, rounded up to 100) for one tile solve.

    Set by a 59M px, 84 % wet tile with the volume cap (7000 MB peak); same-size tiles
    with less flooding need far less. Used as Snakemake `mem_mb`.
    """
    with retry_transient_io(rasterio.open, dem_path) as ds:
        pixels = ds.width * ds.height
    raw_mb = mem_estimate_cfg["base_mb"] + mem_estimate_cfg["bytes_per_pixel"] * pixels / 1e6
    return int(math.ceil(raw_mb / 100.0) * 100)


def oom_marker_path(log_dir: str | Path, tile_id: str) -> Path:
    """Path to the OOM marker file for `tile_id` in `log_dir`."""
    return Path(log_dir) / f"{tile_id}.txt"


def tile_marked_oom(log_dir: str | Path, tile_id: str) -> bool:
    """Return True if `tile_id` has an OOM marker (see `mark_tile_oom`)."""
    return oom_marker_path(log_dir, tile_id).exists()


def mark_tile_oom(log_dir: str | Path, tile_id: str, reason: str) -> None:
    """Mark `tile_id` OOM so its remaining scenarios skip the solve."""
    log_dir = Path(log_dir)
    retry_transient_io(log_dir.mkdir, parents=True, exist_ok=True)
    oom_marker_path(log_dir, tile_id).write_text(reason)


def log_skipped_tile(log_dir: str | Path, tile_id: str, scenario_name: str, reason: str) -> None:
    """Write a `{tile_id}_{scenario_name}.txt` skip marker (one file per job, no write races)."""
    log_dir = Path(log_dir)
    retry_transient_io(log_dir.mkdir, parents=True, exist_ok=True)
    (log_dir / f"{tile_id}_{scenario_name}.txt").write_text(reason)


# Skip-marker substrings for "never eligible to run" (not failures), told apart
# from OOM skips when scanning skipped_tiles/.
NO_STATIONS_REASON = "no water level boundary stations within tile"

NO_UPSTREAM_FLOODING_REASON = "no non-zero water level found in any available overlapping earlier-wave tile"


def write_zero_waterdepth(dem_path: str | Path, output_path: str | Path) -> None:
    """Write an all-zero waterdepth raster for a tile known not to flood.

    Zero is a real answer; the merge ignores nodata as "not computed".
    """
    with retry_transient_io(rasterio.open, dem_path) as src:
        shape = (src.height, src.width)
    save_waterdepth_raster(dem_path, np.zeros(shape, dtype=np.float32), output_path)


class TileOutOfMemoryError(RuntimeError):
    """A tile too large to solve; it is marked in oom_tiles/ and no output is written."""


def output_readable(output_path: str | Path) -> bool:
    """Return whether `output_path` exists and GDAL can read a pixel of it.

    A job killed mid-write may leave a truncated file; reading one pixel validates the structure.
    """
    if not path_ready(output_path):
        return False
    try:
        with rasterio.open(output_path) as src:
            src.read(1, window=((0, 1), (0, 1)))
        return True
    except (rasterio.errors.RasterioIOError, OSError):
        return False


class TileScenarioRunner:
    """Solve or skip the (return period, SLR scenario) runs of one tile and write their rasters.

    What the scenarios share is read once: the tile grid, the MSL stations, the tile's rasters and
    water surface (`load_tile_inputs`), its boundaries.gpkg and the volume cap per return period.
    `run` gives for each scenario what `run_tile_scenario` gives for it alone. `close` (or leaving
    a `with` block) removes a staged boundaries copy. Arguments as `run_tile_scenario`'s.
    """

    def __init__(
        self,
        tile_id: str,
        *,
        dem_path: str,
        mask_path: str,
        friction_path: str,
        lake_river_surface_path: str,
        boundaries_path: str,
        model_outputs: str,
        preprocessing_inputs_dir: str,
        tile_grid_path: str,
        flooding_config: dict[str, Any],
        ocean_code: int,
        stage_boundaries: bool = False,
        static_level_inputs: dict[str, Any] | None = None,
        hydrograph_path: str | None = None,
    ):
        if flooding_config["slr_propagation"] not in SLR_PROPAGATION_MODES:
            raise ValueError(f"simulation.flooding.slr_propagation: {flooding_config['slr_propagation']!r} not in "
                             f"{SLR_PROPAGATION_MODES}")
        if static_level_inputs is None:
            raise ValueError("run_tile_scenario needs static_level_inputs (the local MSL of water cells)")
        if flooding_config["model"] not in FLOOD_MODELS:
            raise ValueError(f"simulation.flooding.model: {flooding_config['model']!r} not in {FLOOD_MODELS}")
        self.tile_id = str(tile_id)
        self.dem_path, self.mask_path, self.friction_path = dem_path, mask_path, friction_path
        self.lake_river_surface_path = lake_river_surface_path
        self.boundaries_path = boundaries_path
        self.model_outputs = model_outputs
        self.preprocessing_inputs_dir = preprocessing_inputs_dir
        self.flooding_config = flooding_config
        self.ocean_code = ocean_code
        self.stage_boundaries = stage_boundaries
        self.static_level_inputs = static_level_inputs
        self.hydrograph_path = hydrograph_path
        self.skipped_dir = os.path.join(model_outputs, "skipped_tiles")
        self.oom_dir = os.path.join(model_outputs, "oom_tiles")
        tile_grid = load_tile_grid(tile_grid_path)
        self.hop_distance = int(tile_grid.loc[tile_grid["tile_id"] == int(tile_id), "hop_distance"].iloc[0])
        self.neighbour_ids = ([int(t) for t in lower_hop_neighbours(tile_grid)[int(tile_id)]]
                              if self.hop_distance >= 1 else [])
        self._msl = None
        self._inputs = None
        self._boundaries = None
        self._staged_boundaries = None
        self._volume_caps: dict = {}

    def __enter__(self) -> "TileScenarioRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._staged_boundaries is not None:
            try:
                os.remove(self._staged_boundaries)
            except OSError:
                pass
            self._staged_boundaries = None

    def neighbour_output(self, neighbour_id: int, scenario: str) -> str:
        return str(tile_event_output(self.model_outputs, neighbour_id, *scenario.split("_", 1)))

    def output_current(self, output_path: str | Path, return_period: str, waterlevel_name: str) -> bool:
        """Return whether `output_path` is readable and no lower-hop neighbour output it was seeded from is newer."""
        if not output_readable(output_path):
            return False
        scenario = make_scenario_name(return_period, waterlevel_name)
        mtime = os.stat(output_path).st_mtime
        for neighbour_id in self.neighbour_ids:
            seed_path = self.neighbour_output(neighbour_id, scenario)
            if path_ready(seed_path) and os.stat(seed_path).st_mtime > mtime:
                return False
        return True

    def _msl_stations(self) -> tuple[np.ndarray, np.ndarray]:
        if self._msl is None:
            self._msl = msl_stations(self.static_level_inputs)
        return self._msl

    def _scenario_boundaries(self, return_period: str, waterlevel_name: str) -> gpd.GeoDataFrame:
        if self._boundaries is None:
            path = self.boundaries_path
            if self.stage_boundaries:
                self._staged_boundaries = _stage_file_locally(path)
                path = self._staged_boundaries
            self._boundaries = retry_transient_io(gpd.read_file, path)
        return select_scenario_boundaries(self._boundaries, return_period, waterlevel_name)

    def _load_inputs(self) -> TileInputs:
        if self._inputs is None:
            settings = flooding_solve_settings(self.flooding_config)
            self._inputs = load_tile_inputs(
                self.dem_path, self.mask_path, self.friction_path, k=settings["k"],
                idw_power=settings["idw_power"], msl_stations=self._msl_stations(),
                lake_river_surface_path=self.lake_river_surface_path,
                lake_river_surface_settings=settings["lake_river_surface_settings"],
                friction_scale_factor=settings["friction_scale_factor"],
                friction_source=settings["friction_source"],
                uniform_attenuation_m_per_km=settings["uniform_attenuation_m_per_km"])
        return self._inputs

    def _neighbour_files(self, scenario: str, output_of) -> list[tuple[str, str, str, str]]:
        # (dem, mask, lake_river_surface, output) per lower-hop neighbour. A neighbour that has not
        # run (or failed) is unknown, not dry: a zero raster here would count as done and never be
        # rerun, so this raises without writing output and a resume / rerun picks it up again.
        available, missing = [], []
        for cand_id in self.neighbour_ids:
            cand_inputs = os.path.join(self.preprocessing_inputs_dir, str(cand_id), "inputs")
            cand = (os.path.join(cand_inputs, "dem.tif"), os.path.join(cand_inputs, "mask.tif"),
                    os.path.join(cand_inputs, "lake_river_surface.tif"), output_of(cand_id))
            # path_ready: os.path.exists would read a shared-mount blip as "not run yet".
            cand_missing = [p for p in cand if not path_ready(p)]
            if cand_missing:
                missing += cand_missing
            else:
                available.append(cand)
        if missing:
            raise FileNotFoundError(f"tile {self.tile_id} {scenario}: {len(missing)} lower-hop neighbour file(s) "
                                    f"missing, nothing written: {missing}")
        return available

    def run(self, return_period: str, waterlevel_name: str, output_path: str) -> dict[str, Any]:
        """Solve or skip one scenario of the tile and write its raster to `output_path`."""
        scenario = make_scenario_name(return_period, waterlevel_name)
        if tile_marked_oom(self.oom_dir, self.tile_id):
            raise TileOutOfMemoryError(f"tile {self.tile_id} {scenario}: marked out-of-memory in {self.oom_dir} by an "
                                       "earlier scenario; give the job more memory, then remove the marker")
        flooding = self.flooding_config
        seed_rows = seed_cols = seed_values = None
        boundaries = None
        skip_reason = None
        if self.hop_distance == 0:
            boundaries = self._scenario_boundaries(return_period, waterlevel_name)
            if boundaries.empty:
                skip_reason = NO_STATIONS_REASON
        else:
            available = self._neighbour_files(scenario, lambda cand_id: self.neighbour_output(cand_id, scenario))
            seed_rows, seed_cols, seed_values = collect_neighbor_wave_seeds(
                self.dem_path, available, self._msl_stations(), int(flooding["knn"]),
                float(flooding["idw_power"]), flooding["lake_river_surface"])
            if len(seed_rows) == 0:
                skip_reason = NO_UPSTREAM_FLOODING_REASON

        if skip_reason is not None:
            log_skipped_tile(self.skipped_dir, self.tile_id, scenario, reason=skip_reason)
            write_zero_waterdepth(self.dem_path, output_path)
            return {"outcome": "skip_no_inundation", "skip_reason": skip_reason}

        static_stations = None
        if flooding["slr_propagation"] == "two_component":
            static_stations = static_station_levels(**self.static_level_inputs, return_period=return_period,
                                                    waterlevel_name=waterlevel_name)
        settings = flooding_solve_settings(flooding)
        start = time.perf_counter()
        try:
            self._load_inputs()
            diagnostics = run_eikonal_python(
                self.dem_path, self.mask_path, self.friction_path, output_path,
                **settings,
                lake_river_surface_path=self.lake_river_surface_path,
                variable=waterlevel_name,
                boundaries=boundaries,
                seed_rows=seed_rows, seed_cols=seed_cols, seed_values=seed_values,
                ocean_code=self.ocean_code,
                static_stations=static_stations, msl_stations=self._msl_stations(),
                return_period=int(return_period.removeprefix("RP")),
                hydrograph_path=self.hydrograph_path,
                tile_inputs=self._inputs, volume_caps=self._volume_caps,
            )
        except MemoryError as exc:
            mark_tile_oom(self.oom_dir, self.tile_id, reason=f"MemoryError in flood_depth_dense ({scenario})")
            raise TileOutOfMemoryError(f"tile {self.tile_id} {scenario}: out of memory in the solve") from exc
        return {"outcome": "solved", "diagnostics": diagnostics, "solve_elapsed_s": time.perf_counter() - start}

    def run_static(self, waterlevel_name: str, output_path: str, return_period: str) -> dict[str, Any]:
        """Write the tile's static flood depth (m) for one SLR scenario: its permanent inundation.

        The two-component solve without the storm tide: land, lake and river cells below the static
        level (`static_inundation`) connected to the coastline (hop 0) or to the lower-hop neighbours'
        static flood (hop>=1), which stands at that level there. Under the eikonal this water flows on
        wherever the static level stands above the land beside it, as in every event, so every return
        period's flood holds it. The SLR fingerprint is read from `return_period`'s scenario files. A
        hop-0 tile without stations, or a hop>=1 tile whose neighbours have no static flood, writes zeros.
        """
        flooding = self.flooding_config
        k, idw_power = int(flooding["knn"]), float(flooding["idw_power"])
        scenario = make_scenario_name(STATIC_EVENT, waterlevel_name)
        rows = cols = values = None
        if self.hop_distance == 0:
            skip_reason = NO_STATIONS_REASON if self._scenario_boundaries(return_period, waterlevel_name).empty else None
        else:
            available = self._neighbour_files(scenario, lambda cand_id: self.neighbour_output(cand_id, scenario))
            rows, cols, values = collect_neighbor_wave_seeds(self.dem_path, available, self._msl_stations(), k,
                                                             idw_power, flooding["lake_river_surface"])
            skip_reason = NO_UPSTREAM_FLOODING_REASON if len(rows) == 0 else None
        if skip_reason is not None:
            write_zero_waterdepth(self.dem_path, output_path)
            return {"outcome": "skip_no_inundation", "skip_reason": skip_reason}

        t = self._load_inputs()
        static_stations = static_station_levels(**self.static_level_inputs, return_period=return_period,
                                                waterlevel_name=waterlevel_name)
        static_level = static_level_grid(t.dem.shape, t.transform, *static_stations, k=k, idw_power=idw_power,
                                         crs=t.crs)
        if rows is None:
            rows, cols = np.nonzero(coastline_mask(t.mask, self.ocean_code))
            values = static_level[rows, cols]
        settings = flooding_solve_settings(flooding)
        if settings["model"] == "eikonal":
            diagnostics = run_eikonal_python(
                self.dem_path, self.mask_path, self.friction_path, output_path,
                **{**settings, "volume_cap_config": None},
                lake_river_surface_path=self.lake_river_surface_path, variable=waterlevel_name,
                seed_rows=rows, seed_cols=cols, seed_values=values, ocean_code=self.ocean_code,
                static_stations=static_stations, msl_stations=self._msl_stations(), tile_inputs=t)
            return {"outcome": "solved", "n_static_wet_cells": diagnostics["n_static_wet_cells"]}
        surface = effective_dem(t.dem, t.mask, t.water_surface_m)
        sources = np.zeros(surface.shape, dtype=bool)
        sources[rows, cols] = True
        wet = static_inundation(surface, t.mask, static_level, sources)
        depth = np.zeros(surface.shape, dtype=np.float32)
        depth[wet] = static_level[wet] - surface[wet]
        save_waterdepth_raster(self.dem_path, depth, output_path)
        return {"outcome": "solved", "n_static_wet_cells": int(wet.sum())}


def run_tile_scenario(
    tile_id: str,
    return_period: str,
    waterlevel_name: str,
    *,
    dem_path: str,
    mask_path: str,
    friction_path: str,
    lake_river_surface_path: str,
    boundaries_path: str,
    output_path: str,
    model_outputs: str,
    preprocessing_inputs_dir: str,
    tile_grid_path: str,
    flooding_config: dict[str, Any],
    ocean_code: int,
    stage_boundaries: bool = False,
    static_level_inputs: dict[str, Any] | None = None,
    hydrograph_path: str | None = None,
) -> dict[str, Any]:
    """Solve or skip one (tile, return period, SLR scenario) and write its raster.

    A tile marked out-of-memory raises TileOutOfMemoryError. Hop-0 tiles use their stations
    (the scenario's column of `boundaries_path`, a boundaries.gpkg); hop>=1 tiles seed from
    strictly-earlier-wave overlapping tiles. No stations, or no wet cell in any neighbour
    output -> zero raster. A missing neighbour dem/mask/waterdepth raises FileNotFoundError and
    writes nothing. MemoryError -> OOM marker + TileOutOfMemoryError, no output.
    `stage_boundaries` copies the GeoPackage to node-local scratch first (HPC).
    `static_level_inputs` (`boundaries.static_level_inputs`) give the local MSL of ocean cells and,
    with `flooding_config["slr_propagation"]` "two_component", the static level. Lake and river
    cells stand on `lake_river_surface_path`, a neighbour's on its own in `preprocessing_inputs_dir`.
    Timing is left to callers. `TileScenarioRunner` runs several scenarios of a tile at once.
    Returns {"outcome": "skip_no_inundation" | "solved", ...}.
    """
    with TileScenarioRunner(
        tile_id, dem_path=dem_path, mask_path=mask_path, friction_path=friction_path,
        lake_river_surface_path=lake_river_surface_path, boundaries_path=boundaries_path,
        model_outputs=model_outputs, preprocessing_inputs_dir=preprocessing_inputs_dir,
        tile_grid_path=tile_grid_path, flooding_config=flooding_config, ocean_code=ocean_code,
        stage_boundaries=stage_boundaries, static_level_inputs=static_level_inputs,
        hydrograph_path=hydrograph_path,
    ) as runner:
        return runner.run(return_period, waterlevel_name, output_path)


def tile_output_complete(model_outputs_dir: str | Path, tile_id: int | str, n_scenarios_per_tile: int) -> bool:
    """Return True once the tile has >= `n_scenarios_per_tile` waterdepth_*.tif outputs.

    Every outcome (solve, OOM, skips) writes one, so this ignores how each finished.
    """
    results_dir = Path(model_outputs_dir) / str(tile_id) / "results"
    if not results_dir.exists():
        return False
    return sum(1 for _ in results_dir.glob("waterdepth_*.tif")) >= n_scenarios_per_tile


def tile_had_no_stations(skipped_dir: str | Path, tile_id: int | str) -> bool:
    """Return True if `tile_id` was skipped for having no boundary stations.

    Station selection depends only on the bbox, so one marker covers all scenarios.
    """
    for marker in Path(skipped_dir).glob(f"{tile_id}_*.txt"):
        if NO_STATIONS_REASON in marker.read_text():
            return True
    return False


def log_run_timing(
    log_dir: str | Path,
    tile_id: str,
    return_period: str,
    waterlevel_name: str,
    elapsed_s: float,
    diagnostics: dict | None = None,
) -> None:
    """Write one JSON timing/outcome record per (tile, return period, SLR) invocation.

    Callers skip the "already done" early return so a trivial time never
    overwrites a real record. `elapsed_s` covers only the solve from
    run_eikonal.py but the scenario's whole turn in its tile's process from run_eikonal_cli.py.
    `diagnostics` (the solve's) is merged into the record.
    """
    log_dir = Path(log_dir)
    retry_transient_io(log_dir.mkdir, parents=True, exist_ok=True)
    record = {
        "tile_id": tile_id,
        "return_period": return_period,
        "waterlevel_name": waterlevel_name,
        "elapsed_s": elapsed_s,
        **(diagnostics or {}),
    }
    path = log_dir / f"{tile_id}_{return_period}_{waterlevel_name}.json"
    path.write_text(json.dumps(record))


def log_simulation_progress(
    model_outputs_dir: str | Path,
    oom_dir: str | Path,
    skipped_dir: str | Path,
    tile_ids: list[int],
    n_scenarios_per_tile: int,
) -> None:
    """Log a tally of tile outcomes across the grid; O(n_tiles), call per finished tile."""
    n_simulated = n_oom = n_no_stations = n_incomplete = 0
    for tile_id in tile_ids:
        if not tile_output_complete(model_outputs_dir, tile_id, n_scenarios_per_tile):
            n_incomplete += 1
        elif tile_marked_oom(oom_dir, tile_id):
            n_oom += 1
        elif tile_had_no_stations(skipped_dir, tile_id):
            n_no_stations += 1
        else:
            n_simulated += 1
    logger.info("[tile progress] %d simulated, %d OOM'd, %d no-stations, %d still running (of %d total tiles)",
                n_simulated, n_oom, n_no_stations, n_incomplete, len(tile_ids))
