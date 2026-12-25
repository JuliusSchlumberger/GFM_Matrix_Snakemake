"""Synthetic checks of studies/boundary_forcing/review_diagnostics helpers."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "studies" / "boundary_forcing"))

from earth import KM_PER_DEG  # noqa: E402


def test_osm_water_keeps_a_channel_narrower_than_a_cell_open(tmp_path: Path) -> None:
    import geopandas as gpd
    from shapely.geometry import box

    from review_diagnostics import OsmWater

    # land everywhere except a 50 m wide north-south channel through lon 0 (50 m < the 100 m cell)
    half_deg = 25e-3 / KM_PER_DEG / 2
    land = gpd.GeoDataFrame(geometry=[box(-1, -1, -half_deg, 1), box(half_deg, -1, 1, 1)], crs="EPSG:4326")
    land.to_file(tmp_path / "land.gpkg")
    water, cell_m, rc = OsmWater(tmp_path / "land.gpkg", np.array([[0.0, 0.0]]), 5.0)(0.0, 0.0, 5.0)
    row, col = rc(np.array([[0.0, 0.0]]))[0]
    assert cell_m == 100.0
    assert water[:, col].all() and water.sum() == water.shape[0]
