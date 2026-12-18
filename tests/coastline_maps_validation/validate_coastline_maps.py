"""Check src/coastline_maps.py on synthetic countries."""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import coastline_maps  # noqa: E402

# AAA and BBB share the meridian at 10 E; CCC is an island.
UNITS = gpd.GeoDataFrame({"ISO": ["AAA", "BBB", "CCC"]},
                         geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10), box(30, 0, 32, 2)], crs="EPSG:4326")


def test_coastline_excludes_shared_land_border():
    coasts = coastline_maps.country_coastlines(UNITS)
    shared = LineString([(10, 1), (10, 9)])
    for iso in ("AAA", "BBB"):
        coast = coasts[coasts["ISO"] == iso].geometry.unary_union
        assert coast.length > 0
        assert coast.intersection(shared.buffer(1e-6)).length < 1e-6
    assert coasts[coasts["ISO"] == "CCC"].geometry.unary_union.length == 8.0


def test_wider_line_class_for_larger_absolute_value():
    classes = coastline_maps.class_index(pd.Series([10.0, 5e3, 2e6]), coastline_maps.ABSOLUTE_BREAKS)
    assert list(classes) == sorted(classes) and classes[0] < classes[-1]
    assert classes[-1] == len(coastline_maps.ABSOLUTE_WIDTHS_PT) - 1


def test_coastless_countries_keep_input_order():
    coasts = coastline_maps.country_coastlines(UNITS)
    assert coastline_maps.coastless_countries(pd.Index(["ZZZ", "AAA", "YYY"]), coasts) == ["ZZZ", "YYY"]
