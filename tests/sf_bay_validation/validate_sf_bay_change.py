"""Global-to-local agreement change classes, their areas and the change map on synthetic grids."""

import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "validation")]
import plot_sf_bay_change as ch  # noqa: E402
from _scoring import _CAT_AGREE, _CAT_DRY, _CAT_NODATA, _CAT_OVER, _CAT_UNDER  # noqa: E402

D, H, M, F, N = _CAT_DRY, _CAT_AGREE, _CAT_UNDER, _CAT_OVER, _CAT_NODATA


def test_each_category_pair_maps_to_its_change_class() -> None:
    g = np.array([[D, H, M, F, H, D, M, F, H, F, N, D]], dtype="uint8")
    loc = np.array([[D, H, H, D, M, F, M, F, F, M, H, N]], dtype="uint8")
    assert ch.change_classes(g, loc).tolist() == [[
        ch.BOTH_DRY, ch.HIT_BOTH, ch.MISS_FIXED, ch.FALSE_ALARM_REMOVED, ch.NEW_MISS, ch.NEW_FALSE_ALARM,
        ch.ERROR_BOTH, ch.ERROR_BOTH, ch.BENCHMARK_DIFFERS, ch.BENCHMARK_DIFFERS, N, N,
    ]]


def test_crosstab_counts_only_cells_both_runs_score() -> None:
    g = np.array([[H, M, F, N]], dtype="uint8")
    loc = np.array([[H, H, D, H]], dtype="uint8")
    table = ch.crosstab_km2(g, loc, cell_km2=0.5)
    assert table.to_numpy().sum() == 1.5
    assert table.loc["global_miss", "local_hit"] == 0.5


def _write(path: Path, cats: np.ndarray, transform: Affine) -> None:
    with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=1, height=cats.shape[0],
                       width=cats.shape[1], transform=transform, crs="EPSG:26910", nodata=N) as dst:
        dst.write(cats, 1)


def test_change_map_takes_coarse_global_cells_onto_the_local_grid(tmp_path, monkeypatch) -> None:
    # Global 30 m: left half miss, right half false alarm; local 10 m: left half hit, right half dry.
    global_cat = np.full((10, 10), M, dtype="uint8")
    global_cat[:, 5:] = F
    local_cat = np.full((30, 30), H, dtype="uint8")
    local_cat[:, 15:] = D
    for name, cats, res in (("global", global_cat, 30.0), ("local", local_cat, 10.0)):
        (tmp_path / name).mkdir()
        _write(tmp_path / name / f"agreement_{ch.OUTPUT_TAG}.tif", cats, Affine(res, 0, 550000.0, 0, -res, 4180000.0))
    monkeypatch.setattr(ch, "load_data_catalog", lambda cfg: None)
    cfg = {"validation": {"permanent_water_source": None, "permanent_water_codes": None}}
    out = tmp_path / "change.png"

    table = ch.plot_sf_bay_change(cfg, tmp_path / "global", tmp_path / "local", out)

    area_km2 = 30 * 30 * 100 / 1e6
    assert np.isclose(table.loc["global_miss", "local_hit"], area_km2 / 2)
    assert np.isclose(table.loc["global_false_alarm", "local_dry"], area_km2 / 2)
    for suffix in (".png", ".pdf", ".txt"):
        assert out.with_suffix(suffix).exists()
    assert (tmp_path / "local" / f"agreement_change_areas_{ch.OUTPUT_TAG}.csv").exists()
