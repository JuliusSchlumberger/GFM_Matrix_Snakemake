"""The exposure/depth report: depth errors pooled exactly over the passed tiles."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
from exposure_depth import report  # noqa: E402
from flood_agreement import DEPTH_ERROR_KEYS, depth_error_sums  # noqa: E402


def _pass_tiles(out_dir: Path, errors: dict[str, np.ndarray]) -> None:
    tiles = out_dir / "tiles"
    tiles.mkdir(parents=True)
    for tid, error_m in errors.items():
        cells = np.ones(error_m.size, dtype=bool)
        arrays = {}
        for weight, w in (("area", np.full(error_m.size, 0.5)), ("pop", np.arange(1.0, error_m.size + 1))):
            sums = depth_error_sums(error_m, np.zeros(error_m.size), cells, w)
            arrays[f"depth_error_{weight}"] = np.array([sums[k] for k in DEPTH_ERROR_KEYS])
            arrays[f"counts_{weight}"] = np.tile([w.sum(), 1.0, 2.0], (4, 1))
        np.savez(tiles / f"{tid}.npz", **arrays)
        (tiles / f"{tid}.json").write_text(json.dumps({"tile_id": tid, "run_key": "eikonal_uniform_cap_rate0.1"}))
    pd.DataFrame({"tile_id": [int(t) for t in errors], "density": 50.0, "density_class": "10-100"}).to_csv(
        out_dir / "tile_density.csv", index=False)


def test_report_pools_the_depth_errors_of_the_tiles_exactly(tmp_path) -> None:
    errors = {"1": np.array([0.1, -0.3, 0.2]), "2": np.array([0.5, -0.05])}
    _pass_tiles(tmp_path, errors)
    report(Namespace(out_dir=tmp_path, all_tiles=True))
    depth = pd.read_csv(tmp_path / "full" / "T4_depth_reliability_exact.csv").set_index("weight")
    err = np.concatenate(list(errors.values()))
    for weight, w in (("area", np.full(err.size, 0.5)), ("pop", np.r_[1.0, 2.0, 3.0, 1.0, 2.0])):
        assert np.isclose(depth.at[weight, "both_flood"], w.sum())
        assert np.isclose(depth.at[weight, "MAE_m"], np.average(np.abs(err), weights=w))
        assert np.isclose(depth.at[weight, "RMSE_m"], np.sqrt(np.average(err ** 2, weights=w)))
        assert np.isclose(depth.at[weight, "ME_m"], np.average(err, weights=w))
        assert np.isclose(depth.at[weight, "deeper_pct"], 100 * w[err > 0].sum() / w.sum())
    assert (tmp_path / "full" / "X4_metrics_by_density_class.png").exists()


def test_report_refuses_tiles_passed_without_depth_errors(tmp_path) -> None:
    _pass_tiles(tmp_path, {"1": np.array([0.1])})
    np.savez(tmp_path / "tiles" / "1.npz", counts_area=np.zeros((4, 3)), counts_pop=np.zeros((4, 3)))
    with pytest.raises(SystemExit, match="rerun exposure_depth_pass.py pass"):
        report(Namespace(out_dir=tmp_path, all_tiles=True))


def test_report_refuses_tiles_passed_with_the_old_depth_error_sums(tmp_path) -> None:
    _pass_tiles(tmp_path, {"1": np.array([0.1])})
    arrays = dict(np.load(tmp_path / "tiles" / "1.npz"))
    np.savez(tmp_path / "tiles" / "1.npz", **{k: v[:3] if k.startswith("depth_error") else v for k, v in arrays.items()})
    with pytest.raises(SystemExit, match="outdated depth-error sums"):
        report(Namespace(out_dir=tmp_path, all_tiles=True))
