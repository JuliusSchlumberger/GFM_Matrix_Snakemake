"""The exchange test lays tiles on the region cells and its updates only add water, up to the one-domain solve."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studies" / "tile_exchange"))
import run_exchange_test as ex  # noqa: E402

RES = 1 / 1200  # 3 arcseconds
X0, Y1 = 100.0, 10.05
SETTINGS = {"k": 2, "idw_power": 3.0, "waterlevel_epsilon_m": 0.03, "water_friction_m_per_m": 1e-5}


def _tile(tile_id: int, rows: tuple[int, int], cols: tuple[int, int]) -> dict:
    return {"tile_id": tile_id, "component_id": 1,
            "geometry": box(X0 + cols[0] * RES, Y1 - rows[1] * RES, X0 + cols[1] * RES, Y1 - rows[0] * RES)}


def _case(static_m: float | None) -> dict:
    # Sea in the bottom 8 rows; land rising 8 cm per row inland. Two coastal tiles side by side, the
    # western one forced 2 m higher, and an inland tile across both.
    shape = (40, 90)
    rows = np.arange(shape[0])[:, None] * np.ones(shape[1])
    mask = np.where(rows >= 32, ex.OCEAN_CODE, ex.LAND_CODE).astype(np.uint8)
    dem = np.where(mask == ex.LAND_CODE, 0.2 + 0.08 * (31 - rows), -5.0).astype(np.float32)
    transform = Affine(RES, 0.0, X0, 0.0, -RES, Y1)
    region = ex.Region(dem, mask, np.full(shape, 1e-4, dtype=np.float32), np.zeros(shape, dtype=np.float32),
                       transform, 91.3, 92.6)
    stations = gpd.GeoDataFrame({"SLR_0": [2.5, 0.5]}, geometry=[Point(X0 + 0.01, 10.02), Point(X0 + 0.07, 10.02)],
                                crs="EPSG:4326")
    tiles = gpd.GeoDataFrame([_tile(1, (15, 40), (0, 45)), _tile(2, (15, 40), (45, 90)), _tile(3, (0, 15), (0, 90))],
                             crs="EPSG:4326")
    part = ex.partition(tiles, transform, shape, mask)
    forcing = ex.Forcing("SLR_0", stations, None if static_m is None else np.full(shape, static_m))
    reference = ex.solve_window(region, forcing, SETTINGS, (0, shape[0], 0, shape[1]))
    results, counts = ex.run_variants(region, forcing, SETTINGS, part, tol_m=0.01)
    surface = ex.effective_dem(region.dem, region.mask, region.water_surface)
    valid = (part.owner >= 0) & (mask != ex.OCEAN_CODE)
    return {"part": part, "reference": reference, "results": results, "counts": counts, "surface": surface,
            "valid": valid}


@pytest.fixture(scope="module")
def case() -> dict:
    return _case(None)


@pytest.fixture(scope="module")
def two_component_case() -> dict:
    # The four coastal land rows stand below a 0.45 m static level, crossed at the water rate.
    return _case(0.45)


def test_tiles_meet_on_the_lattice_and_the_inland_tile_is_one_hop_away(case: dict) -> None:
    part = case["part"]
    assert part.windows == [(15, 40, 0, 45), (15, 40, 45, 90), (0, 15, 0, 90)]
    assert (part.owner >= 0).all() and part.hop.tolist() == [0, 0, 1]
    assert part.partners == [{1, 2}, {0, 2}, {0, 1}]


def test_updates_only_add_water(case: dict) -> None:
    r = case["results"]
    for low, high in (("no_exchange", "one_update"), ("one_update", "converged")):
        a, b = r[low], r[high]
        assert not (np.isfinite(a) & ~np.isfinite(b)).any(), (low, high)  # nothing wet dries
        both = np.isfinite(a) & np.isfinite(b)
        assert (b[both] >= a[both] - 1e-6).all(), (low, high)


def test_one_update_carries_the_high_coast_across_the_side(case: dict) -> None:
    wet = {k: ((v > case["surface"]) & case["valid"]).sum() for k, v in case["results"].items()}
    assert wet["one_update"] > wet["no_exchange"]
    assert case["counts"]["one_update"]["updates"] >= 1


@pytest.mark.parametrize("name", ["case", "two_component_case"])
def test_updates_stop_by_themselves_and_match_one_domain(name: str, request: pytest.FixtureRequest) -> None:
    c = request.getfixturevalue(name)
    level = c["results"]["converged"]
    assert not c["counts"]["converged"]["capped"]
    m = ex.compare(level, c["reference"], c["surface"], c["valid"], 0.0085, np.zeros(level.shape))
    assert m["csi"] > 0.95


def test_two_component_tiles_keep_the_static_level_and_one_update_carries_the_high_coast(
        two_component_case: dict) -> None:
    c = two_component_case
    static = (c["surface"] < 0.45) & c["valid"]
    assert static.any() and (c["results"]["one_update"][static] >= 0.45 - 1e-6).all()
    wet = {k: ((v > c["surface"]) & c["valid"]).sum() for k, v in c["results"].items()}
    assert wet["one_update"] > wet["no_exchange"]
