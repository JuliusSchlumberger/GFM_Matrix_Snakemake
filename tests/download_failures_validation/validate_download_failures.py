"""Benchmark and DEM downloads report failed tiles and stop before a mosaic of a partial set."""

import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "preparation"))
sys.path.insert(0, str(REPO / "validation"))
import ea_coastal_dtm as ea  # noqa: E402
import fetch_england_flood_zones as fez  # noqa: E402
import scotland_lidar_dem as scot  # noqa: E402
import sync_deltadtm  # noqa: E402

TIFF = b"II*\x00" + bytes(16)


class _Reply:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code, self.content = status_code, content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self) -> dict:
        return {"features": []}


def _ea_tiles(names: list[str]) -> gpd.GeoDataFrame:
    squares = [box(5000 * i, 0, 5000 * (i + 1), 5000) for i in range(len(names))]
    return gpd.GeoDataFrame({"tile": names}, geometry=squares, crs=ea.BNG)


def _no_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ea, "_MIN_REQUEST_INTERVAL_S", 0.0)
    monkeypatch.setattr(ea, "_RATE_LIMIT_BACKOFF_S", 0.0)


def test_ea_download_reports_failed_tiles_but_not_a_no_coverage_404(tmp_path: Path, monkeypatch) -> None:
    _no_pauses(monkeypatch)
    answers = {0: _Reply(200, TIFF), 1: _Reply(404), 2: _Reply(500, b"server error"), 3: _Reply(429),
               4: requests.exceptions.ConnectionError("reset")}

    def get_coverage(session, minx, miny, maxx, maxy):
        answer = answers[int(minx // 5000)]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(ea, "_get_coverage", get_coverage)
    failed = ea.download_wcs(_ea_tiles(["tile", "sea", "error", "throttled", "reset"]), tmp_path)
    assert failed == ["error", "throttled", "reset"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tile.tif"]


def test_ea_run_stops_before_the_mosaic_when_a_tile_failed(tmp_path: Path, monkeypatch) -> None:
    out_root = tmp_path / "inputs" / "validation" / "England" / "new_inputs" / "lidar_dem_2m"
    out_root.mkdir(parents=True)
    _ea_tiles(["tile"]).to_file(out_root / "coastal_tiles.gpkg", driver="GPKG")
    mosaics = []
    monkeypatch.setattr(ea, "download_wcs", lambda tiles, outdir: ["tile"])
    monkeypatch.setattr(ea, "mosaic", mosaics.append)
    with pytest.raises(RuntimeError, match="1 tile download"):
        ea.run({"paths": {"root": str(tmp_path)}})
    assert mosaics == []


def test_scotland_download_returns_the_keys_that_failed(tmp_path: Path, monkeypatch) -> None:
    def fetch(session, key, dst, size=None):
        if "bad" in key:
            raise requests.exceptions.HTTPError("HTTP 503")
        return "ok"

    monkeypatch.setattr(scot, "fetch", fetch)
    sel = [("lidar/a_good.tif", 1), ("lidar/b_bad.tif", 1), ("lidar/c_bad.tif", 1)]
    assert scot.download(sel, tmp_path, workers=2) == ["lidar/b_bad.tif", "lidar/c_bad.tif"]
    with pytest.raises(RuntimeError, match="2 tile download"):
        scot.raise_if_failed(["lidar/b_bad.tif", "lidar/c_bad.tif"])


@pytest.mark.parametrize("build_mosaic", [ea.mosaic, lambda tile_dir: scot.mosaic(tile_dir, tile_dir / "dtm.vrt")])
def test_a_mosaic_over_a_tile_gdal_cannot_open_fails(tmp_path: Path, build_mosaic) -> None:
    with rasterio.open(tmp_path / "a.tif", "w", driver="GTiff", height=2, width=2, count=1, dtype="float32",
                       crs=ea.BNG, transform=from_origin(0, 10, 5, 5), nodata=-9999.0) as dst:
        dst.write(np.zeros((1, 2, 2), dtype="float32"))
    (tmp_path / "b.tif").write_bytes(b"truncated download")
    with pytest.raises(RuntimeError, match="b.tif"):
        build_mosaic(tmp_path)


def test_a_tile_extraction_cut_short_leaves_no_file_a_rerun_would_skip(tmp_path: Path, monkeypatch) -> None:
    zip_path = tmp_path / "Europe.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Europe/DeltaDTM_v1_1_N50E000.tif", TIFF * 1000)
    out_dir = tmp_path / "tiles"

    def copy_cut_short(src, dst):
        dst.write(src.read(100))
        raise KeyboardInterrupt

    monkeypatch.setattr(sync_deltadtm.shutil, "copyfileobj", copy_cut_short)
    with pytest.raises(KeyboardInterrupt):
        sync_deltadtm.extract_tifs(zip_path, out_dir)
    assert list(out_dir.iterdir()) == []
    monkeypatch.undo()
    assert sync_deltadtm.extract_tifs(zip_path, out_dir) == 1
    assert (out_dir / "DeltaDTM_v1_1_N50E000.tif").read_bytes() == TIFF * 1000


def _serve(monkeypatch: pytest.MonkeyPatch, *answers) -> list:
    calls = []

    def get(url, params=None, timeout=None):
        calls.append(url)
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return _Reply(answer)

    monkeypatch.setattr(fez.requests, "get", get)
    return calls


@pytest.mark.parametrize("first", [503, 429, requests.exceptions.ConnectionError("dns"), requests.exceptions.Timeout()])
def test_flood_zone_fetch_retries_a_transient_failure(monkeypatch, first) -> None:
    calls = _serve(monkeypatch, first, 200)
    assert fez._get_with_retry("https://example.invalid", None, delay=0) == {"features": []}
    assert len(calls) == 2


@pytest.mark.parametrize("status", [400, 403, 404])
def test_flood_zone_fetch_does_not_retry_a_client_error(monkeypatch, status) -> None:
    calls = _serve(monkeypatch, status, 200)
    with pytest.raises(requests.exceptions.HTTPError):
        fez._get_with_retry("https://example.invalid", None, delay=0)
    assert len(calls) == 1
