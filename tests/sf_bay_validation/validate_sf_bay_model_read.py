"""Test validate_sf_bay._read_model_bay: one chunk -> windowed read, several -> mosaic."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "validation")]
import merge as sfb_merge  # noqa: E402
import validate_sf_bay as sfb  # noqa: E402


def _chunk(path: Path, west: float, value: float) -> None:
    res = 0.01
    with rasterio.open(path, "w", driver="GTiff", dtype="float32", count=1, height=100, width=100,
                       transform=Affine(res, 0, west, 0, -res, 38.0), crs="EPSG:4326", nodata=-9999.0) as dst:
        dst.write(np.full((100, 100), value, dtype="float32"), 1)


def test_single_and_multi_chunk_reads() -> None:
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.tif", Path(td) / "b.tif"
        _chunk(a, -123.0, 1.0)
        _chunk(b, -122.0, 2.0)

        depth, transform, _crs, nodata = sfb._read_model_bay([a], (-122.8, 37.5, -122.2, 37.9))
        assert depth.shape == (40, 60) and (depth == 1.0).all() and nodata == -9999.0, (depth.shape, nodata)
        assert np.isclose(transform.c, -122.8) and np.isclose(transform.f, 37.9)
        print("PASS: one chunk -> windowed read of exactly the bbox")

        depth, transform, _crs, nodata = sfb._read_model_bay([a, b], (-122.3, 37.5, -121.7, 37.9))
        assert depth.shape == (40, 60), depth.shape
        assert (depth[:, :30] == 1.0).all() and (depth[:, 30:] == 2.0).all(), "mosaic must keep each chunk's values"
        assert np.isclose(transform.c, -122.3) and nodata == -9999.0
        print("PASS: two chunks -> mosaic across the shared edge, each side from its own chunk")

        try:
            sfb._read_model_bay([], (-122.3, 37.5, -121.7, 37.9))
        except FileNotFoundError:
            print("PASS: no overlapping chunk -> clear FileNotFoundError")
        else:
            raise AssertionError("expected FileNotFoundError for no chunks")


def test_refine_scoring_reads_centimetre_depths_as_metres(tmp_path, monkeypatch) -> None:
    # Float and int16-cm copies of one depth field must give the 2 m grid the same model depths,
    # equal to reprojecting the whole raster at once.
    rng = np.random.default_rng(0)
    depth = np.round(rng.uniform(0.0, 3.0, (80, 90)), 2).astype("float32")
    depth[:10, :15] = -9999.0
    tr, crs = Affine(10, 0, 560000.0, 0, -10, 4160000.0), "EPSG:26910"
    paths = {}
    for name, dtype, nodata, arr in (
        ("m", "float32", -9999.0, depth),
        ("cm", "int16", sfb_merge.WATERDEPTH_NODATA_INT16,
         np.where(depth == -9999.0, sfb_merge.WATERDEPTH_NODATA_INT16, np.round(depth * 100)).astype("int16")),
    ):
        paths[name] = tmp_path / f"{name}.tif"
        with rasterio.open(paths[name], "w", driver="GTiff", dtype=dtype, count=1, height=80, width=90,
                           transform=tr, crs=crs, nodata=nodata) as dst:
            dst.write(arr, 1)
    shape, btr = (300, 320), Affine(2, 0, 560050.0, 0, -2, 4159990.0)
    monkeypatch.setattr(sfb, "_WINDOW_PX", 64)
    monkeypatch.setattr(sfb._iter_subwindows, "__defaults__", (64,))
    monkeypatch.setattr(sfb.v, "read_permanent_water_mask", lambda *a, **k: np.zeros(a[5], dtype=bool))
    monkeypatch.setattr(sfb, "_rasterize_surveyed_domain", lambda p, t, sh, c: np.ones(sh, dtype=bool))
    seen = {}
    for name, path in paths.items():
        parts = []
        monkeypatch.setattr(sfb._Accumulator, "add", lambda self, m, *a, _p=parts: _p.append(m.copy()))
        _win, mcrs, nodata, _shape = sfb._model_native_window(path, (-122.5, 37.4, -122.0, 37.7))
        assert nodata == -9999.0
        sfb._score_refine_windowed(path, mcrs, nodata, np.zeros(shape, "float32"), btr, crs, shape,
                                   None, None, None, None, 0.1)
        full = np.empty(shape, "float32")
        for win, part in zip(sfb._iter_subwindows(rasterio.windows.Window(0, 0, shape[1], shape[0])), parts):
            full[win.row_off:win.row_off + win.height, win.col_off:win.col_off + win.width] = part
        seen[name] = full
    whole = np.full(shape, sfb.NODATA_SENTINEL, "float32")
    sfb.reproject(source=depth, destination=whole, src_transform=tr, src_crs=crs, dst_transform=btr, dst_crs=crs,
                  src_nodata=-9999.0, dst_nodata=sfb.NODATA_SENTINEL, resampling=sfb.Resampling.bilinear)
    assert np.allclose(seen["m"], seen["cm"], atol=1e-3) and np.allclose(seen["m"], whole, atol=1e-3)


def test_benchmark_window_holds_the_bbox_cells_of_the_full_raster(tmp_path) -> None:
    path = tmp_path / "bench.tif"
    vals = np.arange(300 * 400, dtype="float32").reshape(300, 400)
    vals[0, :] = np.nan
    with rasterio.open(path, "w", driver="GTiff", dtype="float32", count=1, height=300, width=400, crs="EPSG:26910",
                       transform=Affine(50, 0, 560000.0, 0, -50, 4170000.0), nodata=np.nan) as dst:
        dst.write(vals, 1)
    full, tr, _ = sfb._read_benchmark(path)
    assert full.shape == (300, 400) and (full[0] == sfb.NODATA_SENTINEL).all()
    part, ptr, _ = sfb._read_benchmark(path, bbox_4326=(-122.28, 37.56, -122.15, 37.64))
    col, row = round((ptr.c - tr.c) / 50), round((tr.f - ptr.f) / 50)
    assert 0 < part.size < full.size
    assert np.array_equal(part, full[row:row + part.shape[0], col:col + part.shape[1]])
    everything, _, _ = sfb._read_benchmark(path, bbox_4326=(-124.0, 36.0, -120.0, 39.0))
    assert np.array_equal(everything, full)  # a larger bbox changes nothing


def main() -> None:
    test_single_and_multi_chunk_reads()
    print("\nAll SF Bay model-read checks passed.")


if __name__ == "__main__":
    main()
