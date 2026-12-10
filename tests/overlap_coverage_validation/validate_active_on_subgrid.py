"""SFINCS active mask expanded onto its subgrid (sfincs_grid.active_on_subgrid)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
from sfincs_grid import active_on_subgrid  # noqa: E402

DX, X0, Y0, FACTOR = 120.0, 431_637.0, -496.0, 4


def _write_model(model_dir: Path, mask_south_up: np.ndarray, rotation: float = 0.0) -> None:
    # sfincs.ind/msk: active cells by 1-based column-major index, row 0 = the south (n=0) edge.
    nmax, mmax = mask_south_up.shape
    flat = mask_south_up.T.ravel()
    ind = np.flatnonzero(flat)
    rot = f"rotation = {rotation}\n" if rotation else ""
    (model_dir / "sfincs.inp").write_text(
        f"mmax = {mmax}\nnmax = {nmax}\ndx = {DX}\ndy = {DX}\nx0 = {X0}\ny0 = {Y0}\n{rot}epsg = 32650\n")
    np.concatenate([[ind.size], ind + 1]).astype("<u4").tofile(model_dir / "sfincs.ind")
    flat[ind].astype("u1").tofile(model_dir / "sfincs.msk")


@pytest.fixture
def mask_south_up() -> np.ndarray:
    mask = np.zeros((5, 3), dtype=np.uint8)
    mask[0, :] = 2  # southern boundary row
    mask[1:3, 1] = 1
    return mask


def test_unrotated_grid_nests_into_south_up_subgrid(tmp_path, mask_south_up) -> None:
    _write_model(tmp_path, mask_south_up)
    sg_transform = Affine(DX / FACTOR, 0.0, X0, 0.0, DX / FACTOR, Y0)
    shape = (mask_south_up.shape[0] * FACTOR, mask_south_up.shape[1] * FACTOR)
    active = active_on_subgrid(tmp_path, shape, sg_transform)
    assert np.array_equal(active, np.kron(mask_south_up > 0, np.ones((FACTOR, FACTOR), dtype=bool)))


def test_unrotated_grid_nests_into_north_up_subgrid(tmp_path, mask_south_up) -> None:
    _write_model(tmp_path, mask_south_up)
    top = Y0 + DX * mask_south_up.shape[0]
    sg_transform = Affine(DX / FACTOR, 0.0, X0, 0.0, -DX / FACTOR, top)
    shape = (mask_south_up.shape[0] * FACTOR, mask_south_up.shape[1] * FACTOR)
    active = active_on_subgrid(tmp_path, shape, sg_transform)
    assert np.array_equal(active, np.kron(np.flipud(mask_south_up) > 0, np.ones((FACTOR, FACTOR), dtype=bool)))


def test_rotated_grid_keeps_south_up_rows(tmp_path, mask_south_up) -> None:
    _write_model(tmp_path, mask_south_up, rotation=30.0)
    theta = np.deg2rad(30.0)
    d = DX / FACTOR
    sg_transform = Affine(d * np.cos(theta), -d * np.sin(theta), X0, d * np.sin(theta), d * np.cos(theta), Y0)
    shape = (mask_south_up.shape[0] * FACTOR, mask_south_up.shape[1] * FACTOR)
    active = active_on_subgrid(tmp_path, shape, sg_transform)
    assert np.array_equal(active, np.kron(mask_south_up > 0, np.ones((FACTOR, FACTOR), dtype=bool)))


def test_mismatched_origin_raises(tmp_path, mask_south_up) -> None:
    _write_model(tmp_path, mask_south_up)
    sg_transform = Affine(DX / FACTOR, 0.0, X0 + DX, 0.0, DX / FACTOR, Y0)
    shape = (mask_south_up.shape[0] * FACTOR, mask_south_up.shape[1] * FACTOR)
    with pytest.raises(ValueError, match="does not nest"):
        active_on_subgrid(tmp_path, shape, sg_transform)
