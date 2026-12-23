"""Check analysis/plot_protection_failure_map.py on synthetic exposure and coastlines."""

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from shapely.geometry import box  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
import coastline_maps  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "plot_protection_failure_map", REPO_ROOT / "analysis" / "plot_protection_failure_map.py")
pfm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pfm
_spec.loader.exec_module(pfm)

SLR = ["SLR_0", "SLR_500", "SLR_1000"]
SLR_MM = [0.0, 500.0, 1000.0]
RPS = [2, 10, 100]


def _flood_totals(iso, people_by_rp):
    return pd.DataFrame([{"iso": iso, "return_period": f"RP{rp}", "waterlevel_name": slr, "total_exposed_pop": v}
                         for slr, row in zip(SLR, people_by_rp) for rp, v in zip(RPS, row)])


def test_undefended_eai_counts_static_flood_from_p1():
    totals = _flood_totals("AAA", [[100.0, 100.0, 100.0]] * 3)
    without_static = pfm.undefended_eai(totals, pd.Series({"AAA": 0.0}), "SLR_0")
    with_static = pfm.undefended_eai(totals, pd.Series({"AAA": 100.0}), "SLR_0")
    # Constant exposure 100 over p in (0, 1] when the static flood also reaches 100 people.
    assert np.isclose(with_static["AAA"], 100.0)
    assert np.isclose(with_static["AAA"] - without_static["AAA"], 0.25 * 100.0)


def test_benchmark_ratio_flags_new_exposure_and_drops_unexposed():
    ratio = pfm.benchmark_ratio(pd.Series({"AAA": 50.0, "BBB": 5.0, "CCC": 0.0}),
                                pd.Series({"AAA": 100.0, "BBB": 0.0, "CCC": 0.0}))
    assert ratio["AAA"] == 0.5 and np.isinf(ratio["BBB"]) and "CCC" not in ratio.index


def test_failure_counts_scenarios_at_or_above_benchmark():
    ratios = {"S1": pd.Series({"A": 1.0, "B": 0.5, "C": 0.1}), "S2": pd.Series({"A": 2.0, "B": 1.2, "C": 0.2})}
    assert pfm.failure_count(ratios).to_dict() == {"A": 2, "B": 1, "C": 0}


def test_figure_renders_one_map(tmp_path):
    units = gpd.GeoDataFrame({"ISO": ["AAA", "BBB"]}, geometry=[box(0, 0, 10, 10), box(30, 0, 32, 2)],
                             crs="EPSG:4326")
    values = pd.DataFrame({"failed": [4, 0], "protected_2020": [2e6, 50.0]}, index=["AAA", "BBB"])
    labels = ["None", "1 of 4", "2 of 4", "3 of 4", "All 4"]
    pfm.apply_style()
    coasts = coastline_maps.country_coastlines(units).to_crs(pfm.EQUAL_EARTH)
    fig = pfm.plot_protection_failure(units.to_crs(pfm.EQUAL_EARTH), coasts, values, labels)
    maps = [ax for ax in fig.axes if not ax.axison and any(isinstance(c, LineCollection) for c in ax.collections)]
    assert len(maps) == 1
    caption = pfm._caption(values, labels, ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"], 2100, [],
                           {"SSP1-2.6": 387.0, "SSP2-4.5": 507.0, "SSP3-7.0": 630.0, "SSP5-8.5": 716.0}, [])
    assert caption[0].startswith("Without adaptation, current coastal protection fails by 2100 in all 4 SSPs in 1 of 2")
    pfm.save_figure(fig, tmp_path / "fig")
    plt.close(fig)
    assert (tmp_path / "fig.png").stat().st_size > 0
