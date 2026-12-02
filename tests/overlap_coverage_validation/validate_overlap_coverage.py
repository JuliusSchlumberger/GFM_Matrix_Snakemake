"""Coverage weights of overlapping selected SFINCS tiles (sfincs_grid.coverage_weight)."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
from sfincs_grid import coverage_weight, load_footprints  # noqa: E402

CRS = "EPSG:32631"
SHAPE = (300, 400)
TRANSFORM = from_origin(450_000, 5_560_000, 500, 500)


def _footprints(tmp_path):
    tiles = gpd.GeoDataFrame(
        {"tile_id": [1, 2, 3, 4], "category": ["selected", "selected", "selected", "eligible"]},
        geometry=[box(2.4, 49.0, 3.4, 50.0), box(3.2, 49.2, 3.8, 49.8), box(3.7, 49.3, 4.0, 49.6),
                  box(2.4, 49.0, 4.0, 50.0)],
        crs="EPSG:4326",
    )
    path = tmp_path / "tile_selection.gpkg"
    tiles.to_file(path, layer="tiles", driver="GPKG")
    return tiles, load_footprints(path)


def _mask(geom) -> np.ndarray:
    projected = gpd.GeoSeries([geom], crs="EPSG:4326").segmentize(0.01).to_crs(CRS)
    return geometry_mask(list(projected), out_shape=SHAPE, transform=TRANSFORM, invert=True)


def test_weights_sum_to_one_on_every_covered_cell(tmp_path) -> None:
    tiles, footprints = _footprints(tmp_path)
    assert sorted(footprints.index) == ["1", "2", "3"]  # the eligible tile takes no part
    total = np.sum([coverage_weight(SHAPE, TRANSFORM, CRS, t, footprints) for t in footprints.index], axis=0)
    covered = np.any([_mask(g) for g in tiles[tiles.category == "selected"].geometry], axis=0)
    assert np.allclose(total[covered], 1.0) and not total[~covered].any()


def test_an_overlap_is_shared_equally_and_each_tile_keeps_its_own_cells(tmp_path) -> None:
    _, footprints = _footprints(tmp_path)
    big, mid = (coverage_weight(SHAPE, TRANSFORM, CRS, t, footprints) for t in ("1", "2"))
    overlap = _mask(box(3.25, 49.25, 3.35, 49.75))
    assert np.allclose(big[overlap], 0.5) and np.allclose(mid[overlap], 0.5)
    assert np.allclose(big[_mask(box(2.5, 49.1, 3.1, 49.9))], 1.0)
