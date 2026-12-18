"""Check analysis/plot_adaptation_potential_map.py on synthetic countries and exposure tables."""

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from shapely.geometry import box  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
import coastline_maps  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "plot_adaptation_potential_map", REPO_ROOT / "analysis" / "plot_adaptation_potential_map.py")
apm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = apm
_spec.loader.exec_module(apm)

UNITS = gpd.GeoDataFrame({"ISO": ["AAA", "BBB", "CCC"]},
                         geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(30, 0, 32, 2)], crs="EPSG:4326")


def test_reduction_share_bounded_and_unexposed_countries_dropped():
    baseline = pd.Series({"AAA": 1000.0, "BBB": 50.0, "CCC": 0.0})
    strategy = pd.Series({"AAA": 250.0, "BBB": 50.0})
    pot = apm.adaptation_potential(baseline, strategy)
    assert list(pot.index) == ["AAA", "BBB"]
    assert pot.loc["AAA", "reduction"] == 750.0
    assert ((pot["reduction_pct"] >= 0) & (pot["reduction_pct"] <= 100)).all()


def test_figure_renders_one_panel_per_strategy(tmp_path):
    baseline = pd.Series({"AAA": 1e5, "BBB": 2e3, "CCC": 10.0})
    potential = {s: apm.adaptation_potential(baseline, baseline * f)
                 for s, f in {"protect": 0.1, "avoid": 0.9, "retreat": 0.0}.items()}
    apm.apply_style()
    coasts = coastline_maps.country_coastlines(UNITS).to_crs(apm.EQUAL_EARTH)
    fig = apm.plot_adaptation_potential(UNITS.to_crs(apm.EQUAL_EARTH), coasts, potential)
    map_axes = [ax for ax in fig.axes if ax.get_visible() and not ax.axison
                and any(isinstance(c, LineCollection) for c in ax.collections)]
    assert len(map_axes) == len(potential)
    apm.save_figure(fig, tmp_path / "map")
    plt.close(fig)
    assert (tmp_path / "map.png").stat().st_size > 0
