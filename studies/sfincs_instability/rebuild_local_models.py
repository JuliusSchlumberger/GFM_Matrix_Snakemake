"""Rebuild kept calibration SFINCS models so they can run again on this machine.

Run in the hydromt-sfincs-dev env. The tile folder keeps sfincs.inp/.bnd/.msk/.ind, sfincs.bzs.gz
and the 30 m subgrid rasters; this adds the subgrid tables (built as build_sfincs_tile.py builds
them) and sfincs.ini, the HPC run's zs at t=0 (its start levels; -9999 where a cell started dry, as
the build writes it). Read-only on the RP test (<paths.root>/sfincs_rp_test) or, with --base-dir-name,
on the calibration run <paths.root>/<name>; writes <models-dir>/<scenario>_<tile>/base.
Entry point `main()`, e.g. ``python rebuild_local_models.py RP100/926 --models-dir <scratch>/models``.
"""

import argparse
import gzip
import shutil
from pathlib import Path

import netCDF4
import numpy as np
from hydromt_sfincs import SfincsModel

from instability_paths import CONFIG, parse_run, run_dirs, tile_model_dir

KEPT = ("sfincs.inp", "sfincs.bnd", "sfincs.msk", "sfincs.ind")
SUBGRID_NR_PIXELS, SUBGRID_NR_LEVELS, SUBGRID_NRMAX = 4, 20, 2000  # as build_sfincs_tile.py


def rebuild(run_dir: Path, scenario: str, tile: str, models_dir: Path) -> Path:
    src = tile_model_dir(run_dir, tile)
    out = models_dir / f"{scenario}_{tile}" / "base"
    if (out / "sfincs.ini").exists() and (out / "sfincs_subgrid.nc").exists():
        return out
    (out / "subgrid").mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        shutil.copy2(src / name, out / name)
    with gzip.open(src / "sfincs.bzs.gz", "rb") as fi, open(out / "sfincs.bzs", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    for name in ("dep_subgrid.tif", "manning_subgrid.tif"):
        shutil.copy2(src / "subgrid" / name, out / "subgrid" / name)

    sf = SfincsModel(root=str(out), mode="r+", write_gis=False)
    sf.config.read()
    sf.grid.read(data_vars=["mask"])
    mask = sf.grid.data["mask"].values
    with netCDF4.Dataset(src / "sfincs_map.nc") as ds:
        msk_nc = ds["msk"][:].filled(0)
        zs0 = ds["zs"][0].filled(np.nan)
    if msk_nc.shape != mask.shape or not np.array_equal(msk_nc, mask):
        raise ValueError(f"{scenario}/{tile}: the map's msk does not match sfincs.msk (orientation?)")
    sf.subgrid.create(elevation_list=[{"elevation": str(out / "subgrid" / "dep_subgrid.tif")}],
                      roughness_list=[{"manning": str(out / "subgrid" / "manning_subgrid.tif")}],
                      nr_subgrid_pixels=SUBGRID_NR_PIXELS, nr_levels=SUBGRID_NR_LEVELS, nrmax=SUBGRID_NRMAX)
    sf.subgrid.write()
    zsini = np.where(np.isfinite(zs0), zs0, -9999.0).astype(np.float32)
    sf.grid.write_map(map_fn=out / "sfincs.ini", data=zsini, mask=mask, dtype="f4")
    print(f"{scenario}/{tile}: {int((mask > 0).sum())} active cells, {int(np.isfinite(zs0).sum())} wet at t=0 -> {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="e.g. RP100/926")
    p.add_argument("--models-dir", type=Path, required=True, help="~0.4 GB per tile: use a scratch folder")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--base-dir-name", help="a calibration run under paths.root (default: the RP test)")
    args = p.parse_args()
    dirs = run_dirs(args.config, args.base_dir_name)
    for run in args.runs:
        scenario, tile = parse_run(run)
        rebuild(dirs[scenario], scenario, tile, args.models_dir)


if __name__ == "__main__":
    main()
