"""Hit/miss/false-alarm categories, their coarse mosaic and the agreement map on synthetic grids."""

import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "validation"))
from _scoring import (  # noqa: E402
    _CAT_AGREE,
    _CAT_DRY,
    _CAT_OVER,
    _CAT_UNDER,
    AgreementMosaic,
    agreement_categories,
)
from earth import M_PER_DEG  # noqa: E402
from plot_agreement_map import _sorted_rps, agreement_caption, plot_agreement_map  # noqa: E402

NATIVE = Affine(0.001, 0, 0.0, 0, -0.001, 1.0)


def _val_cfg() -> dict:
    return {"benchmark_wet_fraction": 0.5, "primary_threshold_m": 0.01, "plots": {"resolution_m": 200}}


def test_categories_mark_hit_miss_false_alarm_and_leave_outside_domain_dry() -> None:
    model_wet = np.array([[True, False, True, True]])
    fraction = np.array([[1.0, 0.6, 0.4, 1.0]])
    domain = np.array([[True, True, True, False]])
    cats = agreement_categories(model_wet, fraction, domain, wet_fraction=0.5)
    assert cats.tolist() == [[_CAT_AGREE, _CAT_UNDER, _CAT_OVER, _CAT_DRY]]


def test_mosaic_coarse_cell_takes_false_alarm_over_hit(tmp_path) -> None:
    native = np.full((100, 100), _CAT_AGREE, dtype="uint8")
    native[0, 0] = _CAT_OVER
    coarse_m = 0.01 * M_PER_DEG  # 10 native cells per coarse cell
    mosaic = AgreementMosaic([0.0, 0.9, 0.1, 1.0], coarse_m)
    mosaic.add(native, NATIVE)
    assert mosaic.data.shape == (10, 10)
    assert mosaic.data[0, 0] == _CAT_OVER
    assert (mosaic.data.ravel()[1:] == _CAT_AGREE).all()
    out = tmp_path / "agreement.tif"
    mosaic.write(out)
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 4326
        assert np.array_equal(src.read(1), mosaic.data)


def test_band_label_sorts_by_its_first_return_period() -> None:
    assert _sorted_rps(["RP250", "RP100-RP1000", "RP50"]) == ["RP50", "RP100-RP1000", "RP250"]


def test_agreement_map_writes_png_and_caption_with_eb(tmp_path) -> None:
    raster = tmp_path / "agreement.tif"
    data = np.array([[_CAT_AGREE, _CAT_UNDER], [_CAT_OVER, _CAT_DRY]], dtype="uint8")
    with rasterio.open(raster, "w", driver="GTiff", dtype="uint8", count=1, width=2, height=2, nodata=255,
                       crs="EPSG:4326", transform=NATIVE) as dst:
        dst.write(data, 1)
    colors = {"agree": "#4daf4a", "under": "#377eb8", "over": "#e41a1c"}
    png = tmp_path / "agreement.png"
    caption = agreement_caption("synthetic", ["Model RP100"], _val_cfg(), colors)
    plot_agreement_map({"RP100": raster}, None, None, None, png, colors=colors, figsize=(3, 3), dpi=50,
                       rp_metrics={"RP100": {"HR": 0.5, "FAR": 0.5, "CSI": 0.33, "EB": 0.5, "bias": 1.0}},
                       caption=caption)
    assert png.exists()
    text = png.with_suffix(".txt").read_text(encoding="utf-8")
    assert text.startswith("Where the modelled flood extent")
    assert "green hit" in text and "blue miss" in text and "red false alarm" in text
    assert "EB error bias" in text


def test_benchmark_flooding_beyond_the_border_stays_in_scope_and_unmapped_land_does_not(monkeypatch):
    import validation as v
    shape = (4, 6)
    in_country = np.zeros(shape, dtype=bool)
    in_country[:, :3] = True
    monkeypatch.setattr(v, "read_permanent_water_mask", lambda *a, **k: np.zeros(shape, dtype=bool))
    monkeypatch.setattr(v, "read_country_mask", lambda *a, **k: in_country)
    fraction = np.zeros(shape, dtype="float32")
    fraction[:, 3] = 0.6  # mapped flooding just across the border
    in_scope, domain = v.window_scoring_domain(None, "w", [1], "g", {}, "CAN", [0, 0, 1, 1], Affine.identity(),
                                               np.ones(shape, dtype=bool), benchmark_fraction=fraction)
    assert in_scope[:, :4].all()
    assert not in_scope[:, 4:].any()
    assert (domain == in_scope).all()


def test_beyond_border_scoring_is_off_unless_the_catalog_entry_sets_it():
    import validation as v

    class _Source:
        data_type = "GeoDataFrame"

        def __init__(self, meta):
            self.meta = meta

    class _Catalog:
        def get_source(self, key):
            return _Source({"country_iso": "CAN", "score_beyond_border": True} if key == "nb" else {"country_iso": "GBR"})

    assert v.load_benchmark_spec(_Catalog(), "nb").score_beyond_border
    assert not v.load_benchmark_spec(_Catalog(), "wales").score_beyond_border
