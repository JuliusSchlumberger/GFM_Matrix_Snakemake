"""Smoke-test SFINCS build -> run -> postprocess on the smallest finished calibration tile.

Needs the data root (`paths.root`), a local sfincs.exe (`paths.sfincs_exe` in config_local.yml) and a finished
FIXTURE_BASE_DIR_NAME tile; skips otherwise. The tile is only read: its model is built as run_final_tile.sh
builds it, then run and postprocessed, in a local temp dir (pytest's tmp_path), never under the data root.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SFINCS_TILES_DIR = REPO_ROOT / "sfincs_tiles"
sys.path.insert(0, str(SFINCS_TILES_DIR))

from calibration_paths import BASE_DIR_NAME  # noqa: E402
from gfm_config import read_root  # noqa: E402
from run_sfincs_tile import compute_max_inundation  # noqa: E402
from sfincs_grid import parse_sfincs_inp  # noqa: E402
from tile_steps import INPUT_NAMES  # noqa: E402

FIXTURE_BASE_DIR_NAME = BASE_DIR_NAME  # read-only
COAST_OFFSET_CELLS = 3  # config.yml sfincs.coast_offset_cells
CONFIG_DIR = REPO_ROOT / "snakemake_workflow" / "config"
CONFIG_PATH = CONFIG_DIR / "config.yml"
SFINCS_TIMEOUT_S = 300.0


def _run_sfincs(sfincs_exe: Path, model_dir: Path) -> None:
    # Relative file names in sfincs.inp resolve against the working directory.
    proc = subprocess.run([str(sfincs_exe.resolve())], cwd=model_dir, capture_output=True, text=True,
                          timeout=SFINCS_TIMEOUT_S)
    assert proc.returncode == 0, f"SFINCS exited {proc.returncode}:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


def _fixture_tile(root: Path) -> str | None:
    base = root / FIXTURE_BASE_DIR_NAME
    # sfincs.ind holds one index per active cell: the smallest file is the quickest run.
    sizes = sorted((ind.stat().st_size, ind.parents[1].name) for ind in base.glob("*/sfincs_model/sfincs.ind")
                   if (ind.parents[1] / "outputs" / "calibration_run.done").exists())
    for _, t in sizes:
        if all((base / t / "inputs" / f).exists() for f in INPUT_NAMES):
            return t
    return None


def _sfincs_exe() -> Path | None:
    """`paths.sfincs_exe` from config_local.yml (machine-specific), or None if unset."""
    local_path = CONFIG_DIR / "config_local.yml"
    if not local_path.exists():
        return None
    with open(local_path, encoding="utf-8") as f:
        exe = ((yaml.safe_load(f) or {}).get("paths") or {}).get("sfincs_exe")
    return Path(exe) if exe else None


def _prereqs_available() -> tuple[Path, Path, str] | None:
    sfincs_exe = _sfincs_exe()
    if not CONFIG_PATH.exists() or sfincs_exe is None or not sfincs_exe.exists():
        return None
    try:
        root = read_root(CONFIG_PATH)
    except Exception:
        return None
    tile_id = _fixture_tile(root)
    return None if tile_id is None else (root, sfincs_exe, tile_id)


def _build_model(tile_id: str, model_dir: Path) -> None:
    """Build the tile's SFINCS model in `model_dir` with the steps and arguments of run_final_tile.sh."""
    common = ["--tile-id", tile_id, "--config", str(CONFIG_PATH), "--base-dir-name", FIXTURE_BASE_DIR_NAME]
    for script, *args in (
        ("build_elevation.py", "--out", str(model_dir / "elevation_combined.tif")),
        ("build_roughness.py", "--out", str(model_dir / "manning_n.tif")),
        ("build_sfincs_tile.py", "--model-dir", str(model_dir), "--coast-offset-cells", str(COAST_OFFSET_CELLS)),
    ):
        proc = subprocess.run([sys.executable, script, *common, *args], cwd=SFINCS_TILES_DIR,
                              capture_output=True, text=True)
        assert proc.returncode == 0, f"{script} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


def test_build_run_postprocess_produces_plausible_output(tmp_dir: Path) -> None:
    print("=== SFINCS smoke test: full build -> run -> postprocess on a real fixture tile ===")
    prereqs = _prereqs_available()
    if prereqs is None:
        pytest.skip(f"the data root (paths.root), a finished {FIXTURE_BASE_DIR_NAME} tile, and/or the local "
                    "sfincs.exe (paths.sfincs_exe in config_local.yml) aren't available in this environment")
    root, sfincs_exe, tile_id = prereqs
    # The build scripts write only to their --out and --model-dir, so the data root is never written.
    sfincs_dir = tmp_dir / "sfincs_model"
    sfincs_dir.mkdir()
    _build_model(tile_id, sfincs_dir)
    assert (sfincs_dir / "sfincs.inp").exists(), "build_sfincs_tile did not produce sfincs.inp"
    with open(CONFIG_PATH, encoding="utf-8") as f:
        advection = yaml.safe_load(f)["sfincs"]["advection"]
    assert int(parse_sfincs_inp(sfincs_dir / "sfincs.inp")["advection"]) == advection
    print(f"  build: OK, tile {tile_id} from {FIXTURE_BASE_DIR_NAME}, built in {sfincs_dir}, advection={advection}")

    _run_sfincs(sfincs_exe, sfincs_dir)
    map_path = sfincs_dir / "sfincs_map.nc"
    assert map_path.exists(), "SFINCS ran but produced no sfincs_map.nc"
    print("  run: OK, produced sfincs_map.nc")

    land_mask_path = root / FIXTURE_BASE_DIR_NAME / tile_id / "inputs" / "mask.tif"
    hmax, grid_info = compute_max_inundation(sfincs_dir, land_mask_path)

    assert hmax.ndim == 2 and hmax.size > 0, hmax.shape
    finite = hmax[np.isfinite(hmax)]
    # Plausibility only: a units/sign bug gives depths in the thousands of metres.
    if finite.size:
        assert finite.max() < 100.0, f"implausible max depth {finite.max()} m - likely a units/decode bug"
        assert finite.min() >= 0.0, f"negative flood depth {finite.min()} m - should never happen"
    print(f"  postprocess: OK, {finite.size} finite cell(s) of {hmax.size} total"
          + (f", max depth {finite.max():.3f} m" if finite.size else " (tile fully dry this run - not itself a failure)"))
    print("PASS: build -> run -> postprocess completed end to end with a bounded, plausible result")
    print()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sfincs_smoke_") as td:
        try:
            test_build_run_postprocess_produces_plausible_output(Path(td))
        except pytest.skip.Exception as exc:
            print(f"SKIP: {exc}\n")
    print("SFINCS end-to-end smoke test complete.")


if __name__ == "__main__":
    main()
