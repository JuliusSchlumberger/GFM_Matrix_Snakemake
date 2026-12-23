"""studies/boundary_forcing/compare_storm_tide_levels.py on synthetic COAST-RP and product files."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "studies" / "boundary_forcing"))
import compare_storm_tide_levels as cst  # noqa: E402

N_STATIONS = 200
N_NODES = 30
SHIFT_M = 0.1
FALLBACK = (0, 1)


def _write_files(tmp_path: Path, product_ids=None) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(0)
    ids = np.array([f"id_{i}" for i in range(N_STATIONS)])
    coords = {"station_id": ("stations", ids),
              "station_x_coordinate": ("stations", rng.uniform(-180, 180, N_STATIONS)),
              "station_y_coordinate": ("stations", rng.uniform(-60, 80, N_STATIONS))}
    base = rng.uniform(0.5, 5.0, N_STATIONS)
    coast = xr.Dataset({cst._level_var(rp): ("stations", base * (1 + 0.1 * np.log10(rp))) for rp in cst.RPS_YEARS},
                       coords=coords)
    source = np.full(N_STATIONS + N_NODES, "product", dtype=object)
    source[list(FALLBACK)] = "coast_rp"
    source[N_STATIONS:] = "coastline_node"
    n_all = N_STATIONS + N_NODES
    product = xr.Dataset(
        {cst._level_var(rp): ("stations", np.concatenate([coast[cst._level_var(rp)].values + SHIFT_M,
                                                         np.full(N_NODES, 9.0)]))
         for rp in cst.RPS_YEARS} | {"level_source": ("stations", source.astype(str))},
        coords={"station_id": ("stations", np.concatenate([ids if product_ids is None else product_ids,
                                                           [f"node_{n}" for n in range(N_NODES)]])),
                "station_x_coordinate": ("stations", np.zeros(n_all)),
                "station_y_coordinate": ("stations", np.zeros(n_all))})
    mhws = rng.uniform(0.2, 1.5, N_STATIONS)
    table = pd.DataFrame({"station_id": ids, "mhws_m": mhws,
                          **{f"coast_rp_tc_rp{rp}_m": np.where(np.arange(N_STATIONS) % 4 == 0, 9.0, np.nan)
                             for rp in cst.RPS_YEARS},
                          **{f"coast_rp_etc_rp{rp}_m": base for rp in cst.RPS_YEARS}})
    paths = tmp_path / "coast_rp.nc", tmp_path / "product.nc", tmp_path / "levels.parquet"
    coast.to_netcdf(paths[0])
    product.to_netcdf(paths[1])
    table.to_parquet(paths[2])
    return paths


def test_pairs_drop_nodes_and_fallback_stations(tmp_path):
    pairs = cst.load_station_pairs(*_write_files(tmp_path))
    assert len(pairs) == N_STATIONS - len(FALLBACK)
    assert not pairs.station_id.str.startswith("node_").any()


def test_tc_class_where_tc_level_exceeds_extratropical(tmp_path):
    pairs = cst.load_station_pairs(*_write_files(tmp_path))
    is_tc = pairs.station_id.str[3:].astype(int) % 4 == 0
    assert ((pairs.storm_class_rp100 == "tropical cyclone") == is_tc).all()


def test_constant_shift_gives_bias_r1_slope1(tmp_path):
    pairs = cst.load_station_pairs(*_write_files(tmp_path))
    for above_mhws in (False, True):
        stats = cst.comparison_stats(pairs, above_mhws=above_mhws)
        assert np.allclose(stats.median_diff_m, SHIFT_M)
        assert np.allclose(stats.rmsd_m, SHIFT_M)
        assert np.allclose(stats.ols_slope, 1.0)


def test_strong_surge_keeps_top_decile_above_mhws(tmp_path):
    pairs = cst.load_station_pairs(*_write_files(tmp_path))
    strong = cst.strong_surge_stations(pairs, 0.9)
    surge = pairs.coast_rp_rp100_m - pairs.mhws_m
    assert len(strong) == pytest.approx(0.1 * len(pairs), abs=1)
    assert (strong.coast_rp_rp100_m - strong.mhws_m).min() >= surge.quantile(0.9)


def test_misordered_product_stations_are_refused(tmp_path):
    shuffled = np.array([f"id_{i}" for i in range(N_STATIONS)])[::-1]
    with pytest.raises(ValueError, match="order"):
        cst.load_station_pairs(*_write_files(tmp_path, product_ids=shuffled))


def test_both_figures_are_written(tmp_path):
    pairs = cst.load_station_pairs(*_write_files(tmp_path))
    strong = cst.strong_surge_stations(pairs, 0.5)
    out_all, out_strong = tmp_path / "all.png", tmp_path / "strong.png"
    cst.plot_all_stations(pairs, cst.comparison_stats(pairs), out_all)
    cst.plot_strong_surge(strong, cst.comparison_stats(strong, above_mhws=True), out_strong)
    for out in (out_all, out_strong):
        assert out.stat().st_size > 0 and out.with_suffix(".pdf").exists()
