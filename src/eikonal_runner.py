"""Run the flood model per tile in two stages, first solve and update; `TileScenarioRunner` does both.

Used by run_eikonal.py and run_static_inundation.py (Snakemake, `run_tile_event`) and
run_eikonal_cli.py (HPC).
"""

import json
import logging
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.crs
import rasterio.transform
import rasterio.warp
from affine import Affine

from boundaries import (
    collect_edge_seeds,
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
    cell_lonlat,
    flood_depth_dense,
    local_msl_grid,
    seed_water_neighbours,
    static_inundation,
    static_level_grid,
)
from flood_variants import tile_flooding
from hpc_common import _stage_file_locally
from lake_river_surface import LAND_CODE, lake_river_surface, water_surface
from merge import decode_waterdepth_array
from output_paths import STATIC_EVENT, tile_event_output, tile_event_solve_output
from rasters import (
    decode_dem_cm,
    decode_friction_int16,
    decode_waterlevel_cm,
    grid_spacing_m,
    read_lake_river_entry,
    read_lake_river_surface,
    save_waterdepth_raster,
)
from tiles import hop_partners, load_tile_grid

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


def ring_padded(t: TileInputs, ocean_code: int) -> TileInputs:
    """Return `t` on its grid padded by one cell: the ring a tile's partners seed across its sides.

    Ring cells are walls (ground +inf) but where the tile's edge cell is sea, which continues
    outward so that sea reaching the tile's edge still reaches the array's edge (`open_sea_mask`).
    """
    mask = np.pad(t.mask, 1, mode="edge")
    ring = np.ones(mask.shape, dtype=bool)
    ring[1:-1, 1:-1] = False
    mask[ring & (mask != ocean_code)] = LAND_CODE
    surface = np.pad(np.broadcast_to(np.asarray(t.water_surface_m, dtype=np.float32), t.dem.shape), 1, mode="edge")
    return replace(t, dem=np.pad(t.dem, 1, constant_values=np.inf), mask=mask,
                   friction=np.pad(t.friction, 1, mode="edge"), transform=t.transform * Affine.translation(-1, -1),
                   water_surface_m=surface)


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
    seed_neighbours: tuple[np.ndarray, np.ndarray] | None = None,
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
    and the local MSL; `seed_neighbours` (`TileScenarioRunner` with land_path) takes the seeds' stations through water (`msl_stations` from `boundaries.msl_stations`), the ground of ocean cells.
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
    flood_depth_dense leaves its input arrays unchanged. Seeds (`seed_rows`, `seed_cols`,
    `seed_values`) lie on the tile grid padded by one cell (`ring_padded`, `collect_edge_seeds`); the
    tile is solved on that grid and the depth returned on its own.
    """
    if tile_inputs is None:
        tile_inputs = load_tile_inputs(
            dem_path, mask_path, friction_path, k=k, idw_power=idw_power, msl_stations=msl_stations,
            lake_river_surface_path=lake_river_surface_path, lake_river_surface_settings=lake_river_surface_settings,
            friction_scale_factor=friction_scale_factor, friction_source=friction_source,
            uniform_attenuation_m_per_km=uniform_attenuation_m_per_km)
    seeded = seed_rows is not None
    t = ring_padded(tile_inputs, ocean_code) if seeded else tile_inputs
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
        seed_neighbours=seed_neighbours,
    )
    return (waterdepth[1:-1, 1:-1] if seeded else waterdepth), diagnostics


def compute_tile_lake_river_surface(
    dem_path: str | Path, mask_path: str | Path, msl_stations: tuple[np.ndarray, np.ndarray], *, k: int,
    idw_power: float, settings: dict[str, Any], partner_surface_paths: list[str | Path] = (),
    same_hop_surface_paths: list[str | Path] = (),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute a tile's lake/river ground and distance from the sea (float32 m, NaN elsewhere).

    From its dem.tif and mask.tif, on the local MSL and cell size `solve_tile` uses; `settings` is
    simulation.flooding.lake_river_surface (`lake_river_surface.lake_river_surface`).
    `partner_surface_paths` are the lower partners' lake_river_surface.tif: a channel crossing into
    the tile from their sea-connected lakes/rivers starts on their surface. `same_hop_surface_paths`
    are those of partners of equal hop: they start only channels that neither the sea nor a lower
    partner reaches. Returns (surface, sea distance, diagnostics).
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
    for prefix, paths in (("", partner_surface_paths), ("same_hop_", same_hop_surface_paths)):
        if paths:
            level, distance = read_lake_river_entry(paths, settings, transform=transform, shape=dem_m.shape, crs=crs)
            entry |= {f"{prefix}entry_m": level, f"{prefix}entry_sea_distance_m": distance}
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

NO_UPSTREAM_FLOODING_REASON = "no partner tile one hop lower is wet along a shared side"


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
    """Solve and update the events of one tile: (return period, SLR scenario) floods and static floods.

    An event is a return period ("RP100") or STATIC_EVENT, the SLR scenario's permanent flood. Its
    first solve (`solve`) takes a hop-0 tile's coast, the static level there for STATIC_EVENT, or a
    hop>=1 tile's lower-hop partners' final depths across the shared sides; its update (`update`)
    takes its same-hop partners' first solves where they stand over the tile's own edge by more
    than `exchange_tolerance_m`, and keeps the higher level (TODO #78 D8). What the events share is
    read once: the tile grid, the MSL stations, the tile's rasters and water surface
    (`load_tile_inputs`), its boundaries.gpkg and the volume cap per return period, applied only
    to a hop-0 tile's solve from its coast (the only reader of `boundaries_path`). `close` (or
    leaving a `with` block) removes a staged boundaries copy. With `land_path` (OSM land polygons,
    catalog land_polygons) a hop-0 tile's coastline seeds take their stations through the water
    outside the land (`flood_model.seed_water_neighbours`), found once per set of stations; without,
    in a straight line within their ocean component.
    """

    def __init__(
        self,
        tile_id: str,
        *,
        dem_path: str,
        mask_path: str,
        friction_path: str,
        lake_river_surface_path: str,
        model_outputs: str,
        preprocessing_inputs_dir: str,
        tile_grid_path: str,
        flooding_config: dict[str, Any],
        ocean_code: int,
        boundaries_path: str | None = None,
        stage_boundaries: bool = False,
        static_level_inputs: dict[str, Any] | None = None,
        hydrograph_path: str | None = None,
        land_path: str | None = None,
    ):
        if flooding_config["slr_propagation"] not in SLR_PROPAGATION_MODES:
            raise ValueError(f"simulation.flooding.slr_propagation: {flooding_config['slr_propagation']!r} not in "
                             f"{SLR_PROPAGATION_MODES}")
        if static_level_inputs is None:
            raise ValueError("TileScenarioRunner needs static_level_inputs (the local MSL of water cells)")
        if flooding_config["model"] not in FLOOD_MODELS:
            raise ValueError(f"simulation.flooding.model: {flooding_config['model']!r} not in {FLOOD_MODELS}")
        self.tile_id = str(tile_id)
        self.dem_path, self.mask_path, self.friction_path = dem_path, mask_path, friction_path
        self.lake_river_surface_path = lake_river_surface_path
        self.boundaries_path = boundaries_path
        self.model_outputs = model_outputs
        self.preprocessing_inputs_dir = preprocessing_inputs_dir
        self.flooding_config = tile_flooding(flooding_config, tile_id)
        self.ocean_code = ocean_code
        self.stage_boundaries = stage_boundaries
        self.static_level_inputs = static_level_inputs
        self.hydrograph_path = hydrograph_path
        self.skipped_dir = os.path.join(model_outputs, "skipped_tiles")
        self.oom_dir = os.path.join(model_outputs, "oom_tiles")
        tile_grid = load_tile_grid(tile_grid_path)
        self.hop_distance = int(tile_grid.loc[tile_grid["tile_id"] == int(tile_id), "hop_distance"].iloc[0])
        lower, same = hop_partners(tile_grid)
        self.lower_partner_ids, self.same_partner_ids = lower[int(tile_id)], same[int(tile_id)]
        self._msl = None
        self._inputs = None
        self._boundaries = None
        self._staged_boundaries = None
        self._volume_caps: dict = {}
        self.land_path = land_path
        self._seed_neighbours: dict = {}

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

    def partner_output(self, partner_id: int, event: str, waterlevel_name: str, *, first_solve: bool) -> str:
        output = tile_event_solve_output if first_solve else tile_event_output
        return str(output(self.model_outputs, partner_id, event, waterlevel_name))

    def output_current(self, output_path: str | Path, event: str, waterlevel_name: str, *, update: bool) -> bool:
        """Return whether `output_path` is readable and newer than every output it was solved from.

        A first solve takes its lower-hop partners' final depths, an update its own first solve
        and its same-hop partners'.
        """
        if not output_readable(output_path):
            return False
        if update:
            sources = [tile_event_solve_output(self.model_outputs, self.tile_id, event, waterlevel_name),
                       *(self.partner_output(p, event, waterlevel_name, first_solve=True) for p in self.same_partner_ids)]
        else:
            sources = [self.partner_output(p, event, waterlevel_name, first_solve=False) for p in self.lower_partner_ids]
        mtime = os.stat(output_path).st_mtime
        return not any(path_ready(src) and os.stat(src).st_mtime > mtime for src in sources)

    def _msl_stations(self) -> tuple[np.ndarray, np.ndarray]:
        if self._msl is None:
            self._msl = msl_stations(self.static_level_inputs)
        return self._msl

    def _scenario_boundaries(self, return_period: str, waterlevel_name: str) -> gpd.GeoDataFrame:
        if self._boundaries is None:
            if self.boundaries_path is None:
                raise ValueError(f"tile {self.tile_id}: a hop-0 first solve needs boundaries_path")
            path = self.boundaries_path
            if self.stage_boundaries:
                self._staged_boundaries = _stage_file_locally(path)
                path = self._staged_boundaries
            self._boundaries = retry_transient_io(gpd.read_file, path)
        return select_scenario_boundaries(self._boundaries, return_period, waterlevel_name)

    def _neighbours(self, boundaries: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray] | None:
        # The coastline cells' stations through water, per set of station positions (scenarios share it).
        if self.land_path is None:
            return None
        points = boundaries.to_crs("EPSG:4326").geometry
        lonlat = np.column_stack([points.x.to_numpy(), points.y.to_numpy()])
        key = lonlat.tobytes()
        if key not in self._seed_neighbours:
            t = self._load_inputs()
            rows, cols = np.nonzero(coastline_mask(t.mask.astype(np.int8), self.ocean_code))
            k = int(flooding_solve_settings(self.flooding_config)["k"])
            self._seed_neighbours[key] = seed_water_neighbours(
                cell_lonlat(t.transform, rows, cols, t.crs), lonlat, self.land_path, k)
        return self._seed_neighbours[key]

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

    def _partner_files(self, partner_ids: list[int], event: str, waterlevel_name: str, *,
                       first_solve: bool) -> list[tuple[str, str, str, str]]:
        # (dem, mask, lake_river_surface, output) per partner. A partner that has not run (or failed)
        # is unknown, not dry: a zero raster here would count as done and never be rerun, so this
        # raises without writing output and a resume / rerun picks it up again.
        available, missing = [], []
        for partner_id in partner_ids:
            inputs = os.path.join(self.preprocessing_inputs_dir, str(partner_id), "inputs")
            files = (os.path.join(inputs, "dem.tif"), os.path.join(inputs, "mask.tif"),
                     os.path.join(inputs, "lake_river_surface.tif"),
                     self.partner_output(partner_id, event, waterlevel_name, first_solve=first_solve))
            # path_ready: os.path.exists would read a shared-mount blip as "not run yet".
            file_missing = [f for f in files if not path_ready(f)]
            if file_missing:
                missing += file_missing
            else:
                available.append(files)
        if missing:
            raise FileNotFoundError(f"tile {self.tile_id} {event}_{waterlevel_name}: {len(missing)} partner file(s) "
                                    f"missing, nothing written: {missing}")
        return available

    def _edge_seeds(self, partner_ids: list[int], event: str, waterlevel_name: str, *, first_solve: bool):
        flooding = self.flooding_config
        files = self._partner_files(partner_ids, event, waterlevel_name, first_solve=first_solve)
        return collect_edge_seeds(self.dem_path, files, self._msl_stations(), int(flooding["knn"]),
                                  float(flooding["idw_power"]), flooding["lake_river_surface"])

    def _static_stations(self, event: str, waterlevel_name: str, fingerprint_return_period: str):
        # The static level of the SLR scenario: an event's own RP files, the static flood's
        # `fingerprint_return_period`; None where events attenuate the whole level.
        if event != STATIC_EVENT and self.flooding_config["slr_propagation"] != "two_component":
            return None
        return static_station_levels(**self.static_level_inputs, waterlevel_name=waterlevel_name,
                                     return_period=fingerprint_return_period if event == STATIC_EVENT else event)

    def _solve_from(self, event: str, waterlevel_name: str, seeds, fingerprint_return_period: str,
                    boundaries=None) -> tuple[np.ndarray, dict]:
        # Depth (m) of one solve: from the coast (`boundaries`) with the volume cap, or from `seeds`
        # on the padded grid; the static flood of a model passing no water on is its static zone.
        settings = flooding_solve_settings(self.flooding_config)
        static_stations = self._static_stations(event, waterlevel_name, fingerprint_return_period)
        t = self._load_inputs()
        if event == STATIC_EVENT and settings["model"] != "eikonal":
            return _static_zone_depth(t, self.ocean_code, seeds, static_stations, settings), {}
        rows, cols, values = (None, None, None) if seeds is None else seeds
        try:
            return solve_tile(
                self.dem_path, self.mask_path, self.friction_path, variable=waterlevel_name,
                **{**settings, "volume_cap_config": settings["volume_cap_config"] if boundaries is not None else None},
                lake_river_surface_path=self.lake_river_surface_path, boundaries=boundaries,
                seed_rows=rows, seed_cols=cols, seed_values=values, ocean_code=self.ocean_code,
                static_stations=static_stations, msl_stations=self._msl_stations(),
                return_period=None if event == STATIC_EVENT else int(event.removeprefix("RP")),
                hydrograph_path=self.hydrograph_path, tile_inputs=t, volume_caps=self._volume_caps,
                seed_neighbours=self._neighbours(boundaries) if boundaries is not None else None)
        except MemoryError as exc:
            mark_tile_oom(self.oom_dir, self.tile_id, reason=f"MemoryError in flood_depth_dense ({event}_{waterlevel_name})")
            raise TileOutOfMemoryError(f"tile {self.tile_id} {event}_{waterlevel_name}: out of memory in the solve") from exc

    def _check_oom(self, event: str, waterlevel_name: str) -> None:
        if tile_marked_oom(self.oom_dir, self.tile_id):
            raise TileOutOfMemoryError(f"tile {self.tile_id} {event}_{waterlevel_name}: marked out-of-memory in "
                                       f"{self.oom_dir} by an earlier scenario; give the job more memory, then remove "
                                       "the marker")

    def solve(self, event: str, waterlevel_name: str, output_path: str,
              fingerprint_return_period: str | None = None) -> dict[str, Any]:
        """Write the tile's first solve of one event to `output_path`.

        `fingerprint_return_period` picks the static level's SLR fingerprint for STATIC_EVENT. A hop-0
        tile without stations, or a hop>=1 tile none of whose lower-hop partners is wet along their
        shared sides, writes zeros and a skip marker.
        """
        self._check_oom(event, waterlevel_name)
        scenario = make_scenario_name(event, waterlevel_name)
        boundaries = seeds = None
        if self.hop_distance == 0:
            boundaries = self._scenario_boundaries(fingerprint_return_period if event == STATIC_EVENT else event,
                                                   waterlevel_name)
            skip_reason = NO_STATIONS_REASON if boundaries.empty else None
            if event == STATIC_EVENT and skip_reason is None:
                # The sea stands at the static level along the coastline.
                t = self._load_inputs()
                flooding = self.flooding_config
                static_level = static_level_grid(
                    t.dem.shape, t.transform,
                    *self._static_stations(event, waterlevel_name, fingerprint_return_period),
                    k=int(flooding["knn"]), idw_power=float(flooding["idw_power"]), crs=t.crs)
                rows, cols = np.nonzero(coastline_mask(t.mask, self.ocean_code))
                seeds, boundaries = (rows + 1, cols + 1, static_level[rows, cols].astype(np.float64)), None
        else:
            seeds = self._edge_seeds(self.lower_partner_ids, event, waterlevel_name, first_solve=False)
            skip_reason = NO_UPSTREAM_FLOODING_REASON if len(seeds[0]) == 0 else None
        if skip_reason is not None:
            if event != STATIC_EVENT:
                log_skipped_tile(self.skipped_dir, self.tile_id, scenario, reason=skip_reason)
            write_zero_waterdepth(self.dem_path, output_path)
            return {"outcome": "skip_no_inundation", "skip_reason": skip_reason}
        start = time.perf_counter()
        depth, diagnostics = self._solve_from(event, waterlevel_name, seeds, fingerprint_return_period, boundaries)
        save_waterdepth_raster(self.dem_path, depth, output_path)
        return {"outcome": "solved", "diagnostics": diagnostics, "solve_elapsed_s": time.perf_counter() - start}

    def update(self, event: str, waterlevel_name: str, solve_path: str, output_path: str,
               fingerprint_return_period: str | None = None) -> dict[str, Any]:
        """Write the tile's final depth of one event: its first solve updated once from its same-hop partners.

        Seeds are the partners' wet cells along the shared sides standing more than
        `exchange_tolerance_m` over the tile's own level at the cell they border; with none, the
        first solve is the final depth.
        """
        self._check_oom(event, waterlevel_name)
        with retry_transient_io(rasterio.open, solve_path) as src:
            own = np.maximum(decode_waterdepth_array(src.read(1)), 0.0)
        seeds = self._edge_seeds(self.same_partner_ids, event, waterlevel_name, first_solve=True)
        rows, cols, values = seeds
        if len(rows):
            t = self._load_inputs()
            level = np.where(own > 0, effective_dem(t.dem, t.mask, t.water_surface_m) + own, -np.inf)
            inner = level[np.clip(rows - 1, 0, own.shape[0] - 1), np.clip(cols - 1, 0, own.shape[1] - 1)]
            above = values > inner + float(self.flooding_config["exchange_tolerance_m"])
            seeds = (rows[above], cols[above], values[above])
        if not len(seeds[0]):
            save_waterdepth_raster(self.dem_path, own, output_path)
            return {"outcome": "unchanged"}
        start = time.perf_counter()
        depth, diagnostics = self._solve_from(event, waterlevel_name, seeds, fingerprint_return_period)
        save_waterdepth_raster(self.dem_path, np.maximum(own, depth), output_path)
        return {"outcome": "updated", "diagnostics": diagnostics, "solve_elapsed_s": time.perf_counter() - start}


def _static_zone_depth(t: TileInputs, ocean_code: int, seeds, static_stations, settings: dict) -> np.ndarray:
    # Static flood of a model passing no water on: the land below the static level connected to the
    # seeds (padded grid), at that level.
    p = ring_padded(t, ocean_code)
    static_level = static_level_grid(p.dem.shape, p.transform, *static_stations, k=settings["k"],
                                     idw_power=settings["idw_power"], crs=p.crs)
    surface = effective_dem(p.dem, p.mask, p.water_surface_m)
    sources = np.zeros(surface.shape, dtype=bool)
    sources[seeds[0], seeds[1]] = True
    wet = static_inundation(surface, p.mask, static_level, sources)
    depth = np.where(wet, static_level - surface, 0.0).astype(np.float32)
    return depth[1:-1, 1:-1]


def run_tile_event(
    tile_id: str,
    event: str,
    waterlevel_name: str,
    *,
    stage: str,
    output_path: str,
    solve_path: str | None = None,
    fingerprint_return_period: str | None = None,
    **runner_kwargs,
) -> dict[str, Any]:
    """Run one stage of one tile event and write its raster: "solve" (first solve) or "update".

    The update reads the first solve at `solve_path` and writes the final depth to `output_path`.
    `runner_kwargs` are `TileScenarioRunner`'s; `fingerprint_return_period` as its `solve`.
    """
    if stage not in ("solve", "update"):
        raise ValueError(f"run_tile_event: stage {stage!r} is neither 'solve' nor 'update'")
    with TileScenarioRunner(tile_id, **runner_kwargs) as runner:
        if stage == "solve":
            return runner.solve(event, waterlevel_name, output_path, fingerprint_return_period)
        return runner.update(event, waterlevel_name, solve_path, output_path, fingerprint_return_period)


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
