"""rasters.write_flood_fraction: flooded share of each population cell from a merged depth chunk."""

import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402
from rasters import FLOOD_FRACTION_NODATA, write_flood_fraction  # noqa: E402

FINE, COARSE = 0.001, 0.01  # deg: 10 x 10 fine pixels per population cell


def _write(path: Path, data: np.ndarray, res: float, dtype: str, nodata) -> None:
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype=dtype,
                       nodata=nodata, crs="EPSG:4326", transform=Affine(res, 0, 10.0, 0, -res, 50.0)) as dst:
        dst.write(data.astype(dtype), 1)


def test_fraction_is_flooded_pixels_over_all_pixels_of_each_cell(tmp_path: Path) -> None:
    # 4 x 4 population cells (GDAL's average warp misplaces cells of a 2-pixel-wide target).
    depth_cm = np.zeros((40, 40), dtype=np.int16)
    depth_cm[:10, :5] = 50  # cell (0, 0): 50 of 100 pixels deeper than 0.10 m
    depth_cm[:10, 5:6] = 5  # 10 more pixels, but only 0.05 m deep
    depth_cm[10:20, :10] = WATERDEPTH_NODATA_INT16  # cell (1, 0): outside the depth's domain
    depth_cm[10:15, 10:20] = 30  # cell (1, 1): 50 flooded pixels...
    depth_cm[15:20, 10:20] = WATERDEPTH_NODATA_INT16  # ... and 50 outside the domain: still / 100
    _write(tmp_path / "depth.tif", depth_cm, FINE, "int16", WATERDEPTH_NODATA_INT16)
    _write(tmp_path / "population.tif", np.ones((4, 4)), COARSE, "float32", -9999.0)

    write_flood_fraction(tmp_path / "depth.tif", tmp_path / "population.tif", 0.10, tmp_path / "ff.tif", block_size=7)
    with rasterio.open(tmp_path / "ff.tif") as src:
        ff, nodata = src.read(1), src.nodata
    assert nodata == FLOOD_FRACTION_NODATA
    expected = np.zeros((4, 4))
    expected[0, 0], expected[1, 0], expected[1, 1] = 0.5, FLOOD_FRACTION_NODATA, 0.5
    np.testing.assert_allclose(ff, expected, atol=1e-6)


def test_chunk_without_population_gives_an_empty_placeholder(tmp_path: Path) -> None:
    _write(tmp_path / "depth.tif", np.zeros((40, 40), dtype=np.int16), FINE, "int16", WATERDEPTH_NODATA_INT16)
    (tmp_path / "population.tif").write_bytes(b"")
    write_flood_fraction(tmp_path / "depth.tif", tmp_path / "population.tif", 0.10, tmp_path / "ff.tif", block_size=7)
    assert (tmp_path / "ff.tif").stat().st_size == 0
