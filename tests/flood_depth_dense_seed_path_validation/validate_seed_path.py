"""Test flood_depth_dense's explicit-seed path (hop>=1 forcing) vs `boundaries`."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import flood_model as fm  # noqa: E402


def test_seed_propagation_and_pruning() -> None:
    print("=== explicit seed path: propagation from a seed cell stops at a dry barrier ===")
    # Near basin (seed), dem=100 barrier, far basin: the dry barrier passes no water on.
    shape = (5, 15)
    dem = np.zeros(shape, dtype=np.float64)
    dem[:, 5:7] = 100.0
    mask = np.zeros(shape, dtype=np.int64)  # all land: ocean_code never appears
    friction = np.full(shape, 0.001, dtype=np.float64)
    transform = Affine.identity()

    seed_rows = np.array([2])
    seed_cols = np.array([0])
    seed_values = np.array([5.0])

    waterdepth, diagnostics = fm.flood_depth_dense(
        dem, mask, friction, transform,
        seed_rows=seed_rows, seed_cols=seed_cols, seed_values=seed_values,
        cell_dx_m=1.0, cell_dy_m=1.0,
    )
    assert diagnostics == {"n_wet_cells": 25}, diagnostics

    near_basin = waterdepth[:, 0:5]
    barrier = waterdepth[:, 5:7]
    far_basin = waterdepth[:, 7:12]

    assert (near_basin > 0).any(), "expected flooding to propagate into the near basin from the seed"
    print("PASS: near basin (seed-connected) flooded as expected")

    assert not barrier.any(), "barrier (dem=100m, unreachable) must never flood"
    print("PASS: high-dem barrier correctly never floods")

    assert not far_basin.any(), "far basin behind the dry barrier must stay dry"
    print("PASS: far basin behind the barrier stays dry")
    print()


def _dummy_domain() -> tuple[np.ndarray, np.ndarray, np.ndarray, Affine]:
    shape = (3, 3)
    return (
        np.zeros(shape, dtype=np.float64),
        np.zeros(shape, dtype=np.int64),
        np.full(shape, 0.001, dtype=np.float64),
        Affine.identity(),
    )


def test_mutual_exclusivity_validation() -> None:
    print("=== boundaries / seed-triple mutual-exclusivity validation ===")
    dem, mask, friction, transform = _dummy_domain()
    dummy_boundaries = gpd.GeoDataFrame(
        {"waterlevel": [1.0]}, geometry=gpd.points_from_xy([0], [0]), crs="EPSG:4326",
    )
    seed_rows, seed_cols, seed_values = np.array([1]), np.array([1]), np.array([2.0])

    try:
        fm.flood_depth_dense(dem, mask, friction, transform, cell_dx_m=1.0, cell_dy_m=1.0)
        raise AssertionError("expected ValueError when neither boundaries nor seeds are given")
    except ValueError:
        print("PASS: neither boundaries nor seeds given -> ValueError")

    try:
        fm.flood_depth_dense(
            dem, mask, friction, transform,
            boundaries=dummy_boundaries,
            seed_rows=seed_rows, seed_cols=seed_cols, seed_values=seed_values, cell_dx_m=1.0, cell_dy_m=1.0,
        )
        raise AssertionError("expected ValueError when both boundaries and seeds are given")
    except ValueError:
        print("PASS: both boundaries and seeds given -> ValueError")

    try:
        fm.flood_depth_dense(dem, mask, friction, transform, seed_rows=seed_rows, seed_cols=seed_cols,
                             cell_dx_m=1.0, cell_dy_m=1.0)
        raise AssertionError("expected ValueError for a partial seed triple")
    except ValueError:
        print("PASS: partial seed triple (seed_values missing) -> ValueError")
    print()


def main() -> None:
    test_seed_propagation_and_pruning()
    test_mutual_exclusivity_validation()
    print("All flood_depth_dense explicit-seed-path validation checks passed.")


if __name__ == "__main__":
    main()
