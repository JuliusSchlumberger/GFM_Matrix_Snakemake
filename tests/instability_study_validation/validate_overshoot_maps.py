"""Synthetic checks of the overshoot measures of studies/sfincs_instability."""

import sys
from pathlib import Path

import netCDF4
import numpy as np
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "studies" / "sfincs_instability"))

from describe_overlimit_cells import describe  # noqa: E402
from local_numerics_test import compare, set_inp_values  # noqa: E402
from overshoot_maps import (OVER_LIMIT_M, WET_M, excess_above, over_limit, point_spikes, read_peak_map,  # noqa: E402
                            spike_cells, wet_neighbours)
from plot_variant_overshoot import plot as plot_variant_overshoot  # noqa: E402


def _write_map(path: Path, zb: np.ndarray, zs0: np.ndarray, zsmax: np.ndarray, msk: np.ndarray) -> None:
    n, m = zb.shape
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("n", n)
        ds.createDimension("m", m)
        ds.createDimension("time", 1)
        ds.createDimension("timemax", 1)
        for name, data in (("msk", msk), ("zb", zb), ("x", np.tile(np.arange(m) * 100.0, (n, 1))),
                           ("y", np.tile(np.arange(n)[:, None] * 100.0, (1, m)))):
            ds.createVariable(name, "f4", ("n", "m"))[:] = data
        zs = ds.createVariable("zs", "f4", ("time", "n", "m"), fill_value=np.float32(-999))
        zs[:] = np.ma.masked_invalid(zs0[None])
        zmax = ds.createVariable("zsmax", "f4", ("timemax", "n", "m"), fill_value=np.float32(-999))
        zmax[:] = np.ma.masked_invalid(zsmax[None])


def test_single_cell_spike_stands_out_from_its_neighbours():
    zsmax = np.full((5, 5), 1.0)
    zsmax[2, 2] = 2.0
    flat = np.array([12, 0, 6])
    spikes = point_spikes(zsmax, flat)
    assert np.isclose(spikes[0], 1.0)
    assert np.allclose(spikes[1:], 0.0)
    assert spike_cells(zsmax, flat).tolist() == [12]


def test_spike_ignores_dry_neighbours_and_isolated_cells():
    zsmax = np.full((3, 3), np.nan)
    zsmax[1, 1] = 5.0
    assert np.isnan(point_spikes(zsmax, np.array([4])))[0]
    assert spike_cells(zsmax, np.array([], int)).size == 0


def test_wet_neighbours_counts_the_four_sides_only():
    wet = np.zeros((3, 3), bool)
    wet[0, 1] = wet[1, 0] = wet[0, 0] = True
    assert wet_neighbours(wet, np.array([4, 0])).tolist() == [2, 2]


def test_excess_is_measured_from_the_start_level_where_it_is_higher():
    run = {"zsmax": np.array([[3.0, 3.0]]), "start": np.array([[-np.inf, 2.8]])}
    excess = excess_above(run, 2.0)
    assert np.allclose(excess, [[1.0, 0.2]])
    assert over_limit(excess).tolist() == [0]
    assert OVER_LIMIT_M < 1.0


def test_peak_map_counts_only_active_cells_that_rise_above_bed_and_start(tmp_path):
    zb = np.array([[0.0, 0.0, 0.0, 0.0]])
    zs0 = np.array([[np.nan, 1.0, np.nan, np.nan]])
    zsmax = np.array([[1.0, 1.0 + WET_M / 2, WET_M / 2, 1.0]])
    msk = np.array([[1, 1, 1, 2]])
    _write_map(tmp_path / "sfincs_map.nc", zb, zs0, zsmax, msk)
    m = read_peak_map(tmp_path / "sfincs_map.nc")
    assert m["wet"].tolist() == [[True, False, False, False]]
    assert np.isnan(m["zsmax"][0, 1:]).all()
    assert np.isnan(m["status"])


def test_flood_comparison_counts_gained_and_lost_cells():
    a = {"wet": np.array([True, True, False]), "zsmax": np.array([1.0, 2.0, np.nan])}
    b = {"wet": np.array([True, False, True]), "zsmax": np.array([1.5, np.nan, 1.0])}
    c = compare(a, b, "vs")
    assert (c["vs_gained"], c["vs_lost"]) == (1, 1)
    assert np.isclose(c["vs_dz_median_m"], 0.5)


def test_inp_settings_replace_existing_keys_and_append_new_ones():
    text = "theta                = 1\nalpha                = 0.5\n"
    out = set_inp_values(text, {"theta": "0.9", "advection": "0"})
    values = {k.strip(): v.strip() for k, v in (line.split("=") for line in out.splitlines())}
    assert values == {"theta": "0.9", "alpha": "0.5", "advection": "0"}


def _write_model(d: Path, spike_excess_m: float) -> None:
    """Write a 10 x 10 model with 100 m cells: boundary column 0, level 1 m, one cell above it at (5, 4)."""
    d.mkdir(parents=True)
    n = m = 10
    msk = np.ones((n, m))
    msk[:, 0] = 2
    zb = np.full((n, m), -1.0)
    zsmax = np.full((n, m), 1.0)
    zsmax[5, 4] += spike_excess_m
    _write_map(d / "sfincs_map.nc", zb, np.zeros((n, m)), zsmax, msk)
    (d / "sfincs.inp").write_text("dx = 100\ndy = 100\n")
    (d / "sfincs.bnd").write_text("0 500\n")
    (d / "sfincs.bzs").write_text("0 0.0\n3600 1.0\n")
    (d / "subgrid").mkdir()
    dem = np.repeat(np.repeat(zb, 4, axis=0), 4, axis=1)[::-1]
    with rasterio.open(d / "subgrid" / "dep_subgrid.tif", "w", driver="GTiff", height=4 * n, width=4 * m, count=1,
                       dtype="float32", transform=from_origin(-50, n * 100 - 50, 25, 25)) as dst:
        dst.write(dem.astype("float32"), 1)


def test_overlimit_cell_is_described_against_wet_cells_no_further_from_the_boundary(tmp_path):
    _write_model(tmp_path / "7" / "sfincs_model", spike_excess_m=1.0)
    cells = describe((tmp_path, "RP100", 7))
    over = cells[cells["group"] == "over-limit"]
    base = cells[cells["group"] == "baseline"]
    assert len(over) == 1
    assert np.isclose(over["excess_m"].iloc[0], 1.0)
    assert over["dist_boundary_cells"].iloc[0] == 4
    assert len(base) and (base["dist_boundary_cells"] <= 4).all()
    assert (cells["subgrid_relief_m"] == 0).all()


def test_variant_overshoot_quicklook_is_written(tmp_path):
    for variant, excess in (("V0", 1.0), ("V1b", 0.0)):
        _write_model(tmp_path / "RP100_7" / variant, spike_excess_m=excess)
    out = tmp_path / "quicklook.png"
    plot_variant_overshoot(tmp_path, ["RP100/7"], ["V0", "V1b"], out)
    assert out.stat().st_size > 0
