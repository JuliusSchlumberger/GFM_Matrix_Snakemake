"""Subgrid tables of a rebuilt calibration model on a seabed without the 1:50 slope cap (variant V4).

Runs in hydromt-sfincs-dev. The elevation is build_elevation's, rebuilt from the tile's kept inputs
and the run's resolved_config.yml, sampled onto the kept dep_subgrid.tif grid as build_sfincs_tile.py
samples it. The rebuild with the cap must reproduce the kept dep_subgrid.tif, else the inputs or the
elevation code have changed since the run and the variant would differ in more than the seabed.
"""

from pathlib import Path

import numpy as np
import rasterio
from hydromt_sfincs import SfincsModel

from capped_forcing import scenario_config  # also puts src/ and sfincs_tiles/ on sys.path

from boundaries import msl_stations, static_level_inputs  # noqa: E402, I001
from build_elevation import MAX_SEABED_SLOPE, build_combined_elevation, write_elevation  # noqa: E402
from build_sfincs_tile import _reproject_nearest_to_grid  # noqa: E402
from calibration_paths import SUBGRID_NR_PIXELS, same_hop_surfaces  # noqa: E402
from config_utils import catalog_source_path  # noqa: E402

# 1 m drop per m of distance: below the -10 m floor from the first pixel off the shore, so it never binds.
NO_SLOPE_CAP = 1.0
REPRODUCE_TOLERANCE_M = 0.001
SUBGRID_NR_LEVELS, SUBGRID_NRMAX = 20, 2000  # as build_sfincs_tile.py


def _subgrid_elevation(run_dir: Path, tile: str, config: dict, max_seabed_slope: float, dep: dict,
                       scratch: Path) -> tuple[np.ndarray, int]:
    flooding = config["simulation"]["flooding"]
    inputs = run_dir / tile / "inputs"
    combined, info = build_combined_elevation(
        inputs / "dem.tif", inputs / "mask.tif", catalog_source_path(config, "gebco"),
        msl_stations(static_level_inputs(config)), int(flooding["knn"]), float(flooding["idw_power"]),
        flooding["lake_river_surface"], max_seabed_slope=max_seabed_slope,
        same_hop_surface_paths=same_hop_surfaces(inputs))
    tif = scratch / f"elevation_combined_slope{max_seabed_slope:g}.tif"
    write_elevation(tif, combined, info)
    return _reproject_nearest_to_grid(tif, dep["transform"], dep["crs"], dep["shape"]), info["n_seabed_sloped"]


def build_uncapped_subgrid(run_dir: Path, scenario: str, tile: str, base: Path, run: Path, local_root: str) -> None:
    """Write sfincs_subgrid.nc and subgrid/dep_subgrid.tif of `run` on the uncapped seabed.

    `run` must already hold copies (not links to `base`) of sfincs.inp, .msk and .ind.
    """
    config = scenario_config(run_dir, local_root)
    with rasterio.open(base / "subgrid" / "dep_subgrid.tif") as src:
        kept = src.read(1, masked=True).filled(np.nan)
        profile = src.profile.copy()
        dep = {"transform": src.transform, "crs": src.crs, "shape": src.shape}
    scratch = run / "seabed"
    scratch.mkdir(exist_ok=True)
    capped, n_sloped = _subgrid_elevation(run_dir, tile, config, MAX_SEABED_SLOPE, dep, scratch)
    both = np.isfinite(kept)
    worst = float(np.abs(capped[both] - kept[both]).max())
    if worst > REPRODUCE_TOLERANCE_M:
        raise ValueError(f"{scenario}/{tile}: the capped rebuild differs from the kept dep_subgrid.tif by up to "
                         f"{worst:.3f} m: inputs or elevation code changed since the run")
    uncapped, n_left = _subgrid_elevation(run_dir, tile, config, NO_SLOPE_CAP, dep, scratch)
    if n_left:
        raise ValueError(f"{scenario}/{tile}: slope {NO_SLOPE_CAP} still raised {n_left} seabed pixels")

    (run / "subgrid").mkdir(exist_ok=True)
    dep_path = run / "subgrid" / "dep_subgrid.tif"
    with rasterio.open(dep_path, "w", **{**profile, "dtype": "float32", "nodata": np.nan}) as dst:
        dst.write(np.where(both, uncapped, np.nan).astype(np.float32), 1)
    sf = SfincsModel(root=str(run), mode="r+", write_gis=False)
    sf.config.read()
    sf.grid.read(data_vars=["mask"])
    sf.subgrid.create(elevation_list=[{"elevation": str(dep_path)}],
                      roughness_list=[{"manning": str(base / "subgrid" / "manning_subgrid.tif")}],
                      nr_subgrid_pixels=SUBGRID_NR_PIXELS, nr_levels=SUBGRID_NR_LEVELS, nrmax=SUBGRID_NRMAX)
    sf.subgrid.write()
    lowered = both & (uncapped < capped - REPRODUCE_TOLERANCE_M)
    drop = (capped - uncapped)[lowered]
    print(f"{scenario}/{tile} V4: capped rebuild matches the kept subgrid (max {worst * 1000:.1f} mm); "
          f"{n_sloped} seabed pixels were raised by the cap; {int(lowered.sum())} subgrid pixels lower "
          f"without it (median {np.median(drop) if drop.size else 0:.2f} m, max {drop.max() if drop.size else 0:.2f} m)")
