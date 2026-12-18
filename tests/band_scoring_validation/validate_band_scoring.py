"""The return-period band scoring of validation/_scoring on synthetic depths and chunks."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "validation"))
import validation as v  # noqa: E402
from _scoring import _BenchmarkScorer, _read_band_window  # noqa: E402

NODATA = -9999.0
THRESHOLD_M = 0.1
SHAPE = (40, 50)
GRID = Affine(0.01, 0, -2.0, 0, -0.01, 52.0)


def _west_fifth_is_water(gfm_catalog, water_source, water_codes, geogunit_source, iso_lookup, country_iso, bbox,
                         out_transform, model_domain, geogunit_ids=None, dst_crs="EPSG:4326",
                         benchmark_fraction=None):
    in_scope = np.ones(model_domain.shape, dtype=bool)
    in_scope[:, : model_domain.shape[1] // 5] = False
    return in_scope, model_domain & in_scope


@pytest.fixture
def scorer(monkeypatch) -> _BenchmarkScorer:
    monkeypatch.setattr(v, "load_iso_lookup", lambda catalog, source: {})
    monkeypatch.setattr(v, "window_scoring_domain", _west_fifth_is_water)
    val_cfg = {"iso_lookup_source": "flopros", "primary_threshold_m": THRESHOLD_M, "benchmark_supersample": 2,
               "permanent_water_source": "deltadtm_mask", "permanent_water_codes": [1, 2, 3],
               "geogunit_source": "geogunit_protection_units"}
    spec = v.BenchmarkSpec(key="band", data_type="GeoDataFrame", country_iso="GBR")
    benchmark = gpd.GeoDataFrame(geometry=[box(-1.9, 51.7, -1.6, 51.95)], crs="EPSG:4326")
    return _BenchmarkScorer(val_cfg, None, "GBR", spec, benchmark)


def _depths(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    outer = rng.gamma(0.8, 0.3, SHAPE).astype(np.float32)
    return outer, (outer * rng.uniform(0.2, 1.0, SHAPE)).astype(np.float32)


def _chunk(path: Path, depth: np.ndarray) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=SHAPE[0], width=SHAPE[1], count=1, dtype="float32",
                       crs="EPSG:4326", transform=GRID, nodata=NODATA) as dst:
        dst.write(depth, 1)
    return path


def test_band_is_the_in_scope_cells_wet_at_the_outer_rp_and_dry_at_the_inner_rp(scorer) -> None:
    outer, inner = _depths(0)
    block = scorer.score_band(outer, inner, GRID, NODATA)
    band = block.model_wet
    assert band.any()
    assert (outer[band] > THRESHOLD_M).all()
    assert not (inner[band] > THRESHOLD_M).any()
    assert np.array_equal(band, block.domain_mask & (outer > THRESHOLD_M) & (inner <= THRESHOLD_M))


def test_band_domain_needs_model_data_at_both_rps(scorer) -> None:
    outer, inner = _depths(1)
    outer[:5] = NODATA
    inner[:, -5:] = NODATA
    block = scorer.score_band(outer, inner, GRID, NODATA)
    assert np.array_equal(block.model_domain, (outer != NODATA) & (inner != NODATA))
    assert not block.model_wet[:, -5:].any()
    assert scorer.score_band(outer, np.full(SHAPE, NODATA, np.float32), GRID, NODATA) is None


def test_band_sees_the_benchmark_and_scope_of_the_single_rp_scorer(scorer) -> None:
    outer, inner = _depths(2)
    band = scorer.score_band(outer, inner, GRID, NODATA)
    single = scorer.score(outer, GRID, NODATA)
    assert band.fraction.any()
    for name in ("model_domain", "fraction", "not_water", "domain_mask"):
        assert np.array_equal(getattr(band, name), getattr(single, name)), name


def test_band_window_reads_both_chunks_in_the_outer_window(tmp_path) -> None:
    outer, inner = _depths(3)
    outer_path, inner_path = _chunk(tmp_path / "outer.tif", outer), _chunk(tmp_path / "inner.tif", inner)
    depth_outer, depth_inner, transform = _read_band_window(outer_path, inner_path, [-1.8234, 51.5, -1.3, 51.8871])
    col0, row0 = (round(c) for c in ~GRID * (transform.c, transform.f))
    h, w = depth_outer.shape
    assert (transform.a, transform.e) == (GRID.a, GRID.e)
    assert 0 < row0 + h <= SHAPE[0] and 0 < col0 + w <= SHAPE[1]
    assert np.array_equal(depth_outer, outer[row0:row0 + h, col0:col0 + w])
    assert np.array_equal(depth_inner, inner[row0:row0 + h, col0:col0 + w])


def test_band_window_is_none_under_half_a_pixel_of_overlap(tmp_path) -> None:
    outer, inner = _depths(4)
    outer_path, inner_path = _chunk(tmp_path / "outer.tif", outer), _chunk(tmp_path / "inner.tif", inner)
    assert _read_band_window(outer_path, inner_path, [-1.503, 51.7, -1.2, 51.8]) is None
