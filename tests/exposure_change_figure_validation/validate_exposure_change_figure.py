"""Check analysis/plot_exposure_change_figure.py on synthetic exposure, growth and SLR inputs."""

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from shapely.geometry import box  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
import coastline_maps  # noqa: E402
from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "plot_exposure_change_figure", REPO_ROOT / "analysis" / "plot_exposure_change_figure.py")
ecf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ecf
_spec.loader.exec_module(ecf)

SSPS = ["SSP2", "SSP5"]
YEARS = [2020, 2050, 2100]
SLR_MM = [0.0, 500.0, 1000.0]
ISOS = ["AAA", "BBB"]
# EAI grows with sea level; no land motion.
BY_CLASS = pd.DataFrame(
    [[10.0, 200.0, 900.0], [0.0, 50.0, 400.0]], columns=SLR_MM,
    index=pd.MultiIndex.from_tuples([("AAA", 0.0, 0.0), ("BBB", 0.0, 0.0)],
                                    names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN]))
GROWTH = pd.DataFrame({2020: 1.0, 2050: 1.2, 2100: 1.5},
                      index=pd.MultiIndex.from_product([SSPS, ISOS]))
TRAJECTORIES = pd.DataFrame(
    {f"{s}_{q}": [0.0, 150.0 * k, 600.0 * k] for s in SSPS for q, k in zip(ecf.SLR_QUANTILES, (0.8, 1.0, 1.3))},
    index=pd.Index(YEARS, name="year"))
UNITS = gpd.GeoDataFrame({"ISO": ISOS}, geometry=[box(0, 0, 10, 10), box(30, 0, 32, 2)], crs="EPSG:4326")


def _eai():
    return ecf.eai_by_slr_quantile(BY_CLASS, SLR_MM, GROWTH, SSPS, YEARS, TRAJECTORIES, ISOS)


def test_slr_band_brackets_median_and_closes_at_reference_year():
    eai = _eai()
    for s in SSPS:
        for y in YEARS:
            col = f"EAI_{s}_{y}"
            assert (eai["p17"][col] <= eai["p50"][col]).all() and (eai["p50"][col] <= eai["p83"][col]).all()
        ref = f"EAI_{s}_{ecf.REFERENCE_YEAR}"
        assert np.allclose(eai["p17"][ref], eai["p83"][ref])


def test_median_mismatch_with_table_raises():
    p50 = _eai()["p50"]
    ecf.check_median_matches_table(p50, p50.copy())
    with pytest.raises(ValueError, match="differs"):
        ecf.check_median_matches_table(p50, p50 * 1.01)


def test_new_exposure_gets_open_top_factor_and_unexposed_dropped():
    change = ecf.exposure_change(pd.Series({"AAA": 10.0, "BBB": 0.0, "CCC": 0.0}),
                                 pd.Series({"AAA": 250.0, "BBB": 40.0, "CCC": 0.0}))
    assert list(change.index) == ["AAA", "BBB"]
    assert change.loc["AAA", "factor"] == 25.0 and change.loc["AAA", "increase"] == 240.0
    assert np.isinf(change.loc["BBB", "factor"])


def test_figure_renders_two_maps_and_global_series(tmp_path):
    eai = _eai()
    global_eai = {q: pd.DataFrame({s: [df[f"EAI_{s}_{y}"].sum() for y in YEARS] for s in SSPS}, index=YEARS)
                  for q, df in eai.items()}
    change = {s: ecf.exposure_change(eai["p50"][f"EAI_{s}_2020"], eai["p50"][f"EAI_{s}_2100"]) for s in SSPS}
    labels = {"SSP2": "SSP2-4.5", "SSP5": "SSP5-8.5"}
    ecf.apply_style()
    coasts = coastline_maps.country_coastlines(UNITS).to_crs(ecf.EQUAL_EARTH)
    fig = ecf.plot_exposure_change(UNITS.to_crs(ecf.EQUAL_EARTH), coasts, change, global_eai, SSPS, labels, 2100)
    series_ax = next(ax for ax in fig.axes if ax.get_xlabel() == "Year")
    assert sum(len(line.get_xdata()) > 1 for line in series_ax.get_lines()) == len(SSPS)
    assert len(series_ax.containers) == len(SSPS)  # one end-year range bar per SSP
    caption = ecf._caption(change, global_eai, SSPS, labels, 2100, [])
    assert caption[0].startswith("Without adaptation")
    ecf.save_figure(fig, tmp_path / "fig")
    plt.close(fig)
    assert (tmp_path / "fig.png").stat().st_size > 0


def test_ssp_label_from_cmip6_code():
    assert ecf.ssp_label("SSP2", {"SSP2": 245}) == "SSP2-4.5"
    assert ecf.ssp_label("SSP1", {"SSP1": 119}) == "SSP1-1.9"
