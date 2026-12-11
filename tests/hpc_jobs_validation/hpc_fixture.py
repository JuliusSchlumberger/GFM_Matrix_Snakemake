"""Synthetic HPC site: five touching tiles over hops 0 and 1 and four chunks, a config dir with local + site layers."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import geopandas as gpd
import yaml
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[2]
LINUX_ROOT = "/p/fx/root"
LINUX_CODE = "/u/fx/code"
# Below the data root, as config.yml sets them: the tile grid and the production run root.
TILE_GRID = "processed_inputs/tiling/tile_grid.gpkg"
RUN_ROOT = "main_production"
GFM_PY = "/envs/gfm/bin/python"
SFINCS_PY = "/envs/sfincs/bin/python"
JOB_ENV = ["unset PROJ_LIB PROJ_DATA GDAL_DATA", "export HDF5_USE_FILE_LOCKING=FALSE"]

# Hop-0 tiles 1 and 2 share a side; hop-1 tile 5 borders 2 and hop-1 tile 4 borders 3, in another
# component. They cover the 5-degree chunks N00E000, N00E005, N00E010 and N05E000.
TILES = [  # tile_id, hop_distance, component_id, bbox (EPSG:4326)
    (1, 0, 1, (0.0, 1.0, 1.0, 2.0)),
    (2, 0, 1, (1.0, 1.0, 2.0, 2.0)),
    (3, 0, 2, (6.0, 1.0, 7.0, 2.0)),
    (4, 1, 2, (7.0, 1.0, 11.5, 1.5)),
    (5, 1, 1, (1.0, 2.0, 2.0, 7.0)),
]
# The mtime of every output of a stage of a hop: stages in run order, each later than the one before.
STAGE_MTIMES = {(hop, stage): 1_000_000.0 + 10.0 * (2 * hop + i) for hop in range(4)
                for i, stage in enumerate(("solve", "update"))}
TIERS = [
    {"hops": [0], "n_nodes": 2, "partition": "24vcpu", "cpus_per_task": 24, "mem": "168G", "time": "0-16:00:00"},
    {"hops": None, "n_nodes": None, "partition": "1vcpu", "cpus_per_task": 1, "mem": "7G", "time": "0-01:00:00"},
]


def site(state_root: str, tiers: bool = False) -> dict:
    four = {"partition": "4vcpu", "cpus_per_task": 4, "mem": "30G"}
    hpc = {
        "account": "acct1",
        "python": {"gfm": GFM_PY, "sfincs": SFINCS_PY},
        "container": {"cmd": "apptainer", "sfincs_image": "docker://deltares/sfincs-cpu:test"},
        "state_root": state_root,
        "job_env": JOB_ENV,
        "profiles": {
            "default": {"partition": "1vcpu", "mem": "7G"},
            "flood_totals": {"partition": "24vcpu", "cpus_per_task": 24, "mem": "32G"},
            "sfincs_tile": dict(four),
            "sfincs_post": {**four, "time": "0-12:00:00"},
            "preprocess": {**four, "time": "2-00:00:00"},
            "lake_river_surfaces": {"partition": "16vcpu", "cpus_per_task": 16, "mem": "120G", "time": "0-06:00:00"},
            "validation": {**four, "time": "2-00:00:00"},
            "simulate_packed": {**four, "time": "0-08:00:00"},
        },
    }
    if tiers:
        hpc["wave_tiers"] = TIERS
    return {"paths": {"root": LINUX_ROOT, "code_root": LINUX_CODE}, "hpc": hpc}


def make_fixture(base: Path, *, n_nodes: int = 2, all_hop0: bool = False, tiers: bool = False,
                 merge_only: bool = False, overrides: dict | None = None) -> Path:
    """Build the fixture under `base`; return its config.yml (siblings: config_local.yml, config_hpc.yml).

    `overrides` (section -> values) is merged into config_local.yml.
    """
    if base.exists():
        shutil.rmtree(base)
    root, cfg_dir = base / "root", base / "config"
    cfg_dir.mkdir(parents=True)
    shutil.copy(REPO / "snakemake_workflow" / "config" / "config.yml", cfg_dir / "config.yml")
    local = {
        "paths": {"root": root.as_posix(), "code_root": REPO.as_posix()},
        "boundary_conditions": {"return_periods": [100], "waterlevel_names": ["SLR_0", "SLR_500"]},
        "adaptation": {"slr_intensities": []},
        "hpc": {"n_nodes": n_nodes},
        "postprocessing": {"merge_only": merge_only},
    }
    for section, values in (overrides or {}).items():
        local[section] = {**local.get(section, {}), **values} if isinstance(values, dict) else values
    (cfg_dir / "config_local.yml").write_text(yaml.safe_dump(local), encoding="utf-8")
    (cfg_dir / "config_hpc.yml").write_text(yaml.safe_dump(site((base / "state").as_posix(), tiers)),
                                            encoding="utf-8")
    (root / TILE_GRID).parent.mkdir(parents=True)
    gpd.GeoDataFrame(
        {"tile_id": [t for t, *_ in TILES], "hop_distance": [0 if all_hop0 else h for _, h, _, _ in TILES],
         "component_id": [c for _, _, c, _ in TILES]},
        geometry=[box(*b) for *_, b in TILES], crs="EPSG:4326",
    ).to_file(root / TILE_GRID, driver="GPKG")
    return cfg_dir / "config.yml"


def add_tile_outputs(base: Path, tile_id: int, hop: int, waterlevel_names: list[str],
                     stages: tuple[str, ...] = ("solve", "update")) -> None:
    """Write a tile's RP100 and static outputs of each stage, the first solves under results/solve/."""
    results = base / "root" / RUN_ROOT / "model_outputs" / str(tile_id) / "results"
    for stage in stages:
        d = results / "solve" if stage == "solve" else results
        d.mkdir(parents=True, exist_ok=True)
        for n in waterlevel_names:
            for name in (f"waterdepth_RP100_{n}.tif", f"static_waterdepth_{n}.tif"):
                (d / name).write_bytes(b"x")
                os.utime(d / name, (STAGE_MTIMES[(hop, stage)],) * 2)


def add_sim_results(base: Path) -> None:
    """Tiles 1 and 4 done, tile 2 half done, both stages."""
    hops = {t: h for t, h, _, _ in TILES}
    for tid, names in ((1, ["SLR_0", "SLR_500"]), (4, ["SLR_0", "SLR_500"]), (2, ["SLR_0"])):
        add_tile_outputs(base, tid, hops[tid], names)


def add_sfincs_calibration(base: Path, base_dir_name: str = "sfincs_comparison") -> Path:
    """Tiles 1, 2, 3, 5 selected, 5 done; footprints of 0.5, 0.2 and 1 deg. Return the base dir."""
    b = base / "root" / base_dir_name
    (b / "_analysis").mkdir(parents=True, exist_ok=True)
    (b / "tile_ids.txt").write_text("1\n2\n3\n5\n")
    gpd.GeoDataFrame({"tile_id": [1, 2, 3, 5]},
                     geometry=[box(0.1, 0.1, 0.6, 0.6), box(1.0, 1.0, 1.2, 1.2), box(6.0, 1.0, 7.0, 2.0),
                               box(1.0, 6.0, 2.0, 7.0)],
                     crs="EPSG:4326").to_file(b / "_analysis" / "tile_selection.gpkg", layer="tiles")
    (b / "5" / "outputs").mkdir(parents=True, exist_ok=True)
    (b / "5" / "outputs" / "calibration_run.done").write_text("x")
    return b


def jobs(submit_local: Path) -> dict[str, dict]:
    """Return the jobs.json next to a submit script, by job name."""
    manifest = json.loads((submit_local.parent / f"{submit_local.stem}.jobs.json").read_text())
    return {j["name"]: j for j in manifest["jobs"]}


def local_path(linux: str, base: Path) -> Path:
    """Map a fixture Linux path (/p/fx/root/...) back to the local fixture tree."""
    return base / "root" / Path(linux).relative_to(LINUX_ROOT)


def assert_common_job_shape(script: Path, env: str = "gfm") -> None:
    """Every job: account, interpreter exports, its env's bin first on PATH, the common env lines."""
    text = script.read_text()
    assert "#SBATCH --account=acct1" in text
    assert f'export GFM_PY="{GFM_PY}"' in text and f'export SFINCS_PY="{SFINCS_PY}"' in text
    assert f'export PATH="/envs/{env}/bin:$PATH"' in text
    for line in JOB_ENV:
        assert line in text
    name = re.search(r"#SBATCH --job-name=(\S+)", text).group(1)
    assert f"/{name}_%j.out" in text and f"/{name}_%j.err" in text
    for banned in ("env_activate", "module load", "conda activate", "site_env"):
        assert banned not in text
    assert not re.search(r"(^|[\s(])python\s", text, re.M), "bare python on PATH"
    assert not re.search(r"(?<!-m )\bsnakemake\s", text), "snakemake not via $GFM_PY -m"
