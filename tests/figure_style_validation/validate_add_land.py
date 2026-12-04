"""figure_style.add_land fills the DeltaDTM mask's land cells in LAND_COLOR."""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import to_rgba
from osgeo import gdal
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import figure_style  # noqa: E402

CELL_DEG = 0.05
WEST, NORTH = 10.0, 50.0
BOUNDS = (WEST, NORTH - 4 * CELL_DEG, WEST + 8 * CELL_DEG, NORTH)


def _write_mask(data_root: Path, mask: np.ndarray) -> Path:
    """Write `mask` (DeltaDTM codes: 0 land, 1 ocean) as <data_root>'s DeltaDTM mask VRT; return its path."""
    mask_dir = data_root / "inputs" / "DeltaDTM_masks"
    mask_dir.mkdir(parents=True)
    tile = mask_dir / "tile.tif"
    with rasterio.open(tile, "w", driver="GTiff", width=mask.shape[1], height=mask.shape[0], count=1,
                       dtype="uint8", crs="EPSG:4326", transform=from_origin(WEST, NORTH, CELL_DEG, CELL_DEG)) as dst:
        dst.write(mask.astype("uint8"), 1)
    # GDAL 3.8 warns that its process-wide exception mode is unset; the test leaves that switch alone.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        vrt = gdal.BuildVRT(str(mask_dir / "deltadtm_mask.vrt"), [str(tile)])
        vrt.FlushCache()
        del vrt
    return mask_dir / "deltadtm_mask.vrt"


def test_add_land_fills_only_the_land_half_in_land_color(tmp_path: Path) -> None:
    mask = np.ones((4, 8), dtype="uint8")
    mask[:, :4] = 0
    mask_vrt = _write_mask(tmp_path, mask)
    fig, ax = plt.subplots()
    figure_style.add_land(ax, mask_vrt, BOUNDS, tmp_path / "cache")

    assert len(ax.collections) == 1
    land = ax.collections[0]
    assert all(tuple(face) == to_rgba(figure_style.LAND_COLOR) for face in land.get_facecolors())
    vertices = np.vstack([path.vertices for path in land.get_paths()])
    assert np.allclose([vertices[:, 0].min(), vertices[:, 0].max()], [WEST, WEST + 4 * CELL_DEG])
    assert np.allclose([vertices[:, 1].min(), vertices[:, 1].max()], [BOUNDS[1], NORTH])
    assert list((tmp_path / "cache").glob("land_polygons_*.pkl"))
    plt.close(fig)


def test_add_land_draws_nothing_where_the_mask_has_no_land(tmp_path: Path) -> None:
    mask_vrt = _write_mask(tmp_path, np.ones((4, 8), dtype="uint8"))
    fig, ax = plt.subplots()
    figure_style.add_land(ax, mask_vrt, BOUNDS, tmp_path / "cache")
    assert not ax.collections
    plt.close(fig)
