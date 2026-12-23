"""exposure_fractions on hand-counted chunks: 2 x 2 exposure cells of 10 x 10 pixels each.

Cell (0, 0) is half sea, so its land is 50 pixels; the others are all land. Depths in cm.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from exposure_analysis import avoid_exposure, protect_exposure, relocated_exposure, retreat_amount_and_capacity  # noqa: E402
from exposure_fractions import (  # noqa: E402
    FLOODED, FLOODPLAIN, LAND_AREA_KM2, LAND_PIXELS, defended_band, outside_band, read_bands, write_design_depth_chunk,
    write_exposure_fractions, write_land_chunk,
)
from lake_river_surface import LAKE_CODE, LAND_CODE, MASK_NODATA_CODE, OCEAN_CODE  # noqa: E402
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402
from protection import design_return_periods, snap_return_period  # noqa: E402

FINE, COARSE = 0.001, 0.01  # deg
ORIGIN = (10.0, 50.0)
THRESHOLD_CM = 10


def _write(path: Path, data: np.ndarray, res: float, dtype: str, nodata) -> Path:
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype=dtype,
                       nodata=nodata, crs="EPSG:4326", transform=Affine(res, 0, ORIGIN[0], 0, -res, ORIGIN[1])) as dst:
        dst.write(data.astype(dtype), 1)
    return path


def _depth(path: Path, cm: np.ndarray) -> Path:
    return _write(path, cm, FINE, "int16", WATERDEPTH_NODATA_INT16)


def _chunk(tmp: Path) -> dict[str, Path]:
    mask = np.full((20, 20), LAND_CODE)
    mask[:10, :5] = OCEAN_CODE  # cell (0, 0): half sea
    mask[15:20, 15:20] = MASK_NODATA_CODE  # cell (1, 1): outside DeltaDTM coverage, still land
    paths = {
        "mask": _write(tmp / "mask.tif", mask, FINE, "uint8", None),
        "population": _write(tmp / "population.tif", np.full((2, 2), 100.0), COARSE, "float32", -99999.0),
        "geogunit": _write(tmp / "geogunit.tif", np.array([[1, 1], [2, -1]]), COARSE, "int32", -1),
        "land_mask": tmp / "land_mask.tif", "land_grid": tmp / "land_grid.tif",
    }
    paths["reference"] = _depth(tmp / "reference.tif", np.zeros((20, 20)))
    write_land_chunk(paths["reference"], paths["mask"], paths["population"], paths["land_mask"], paths["land_grid"],
                     block_size=7)
    return paths


def test_land_excludes_water_and_keeps_pixels_outside_deltadtm_coverage(tmp_path: Path) -> None:
    paths = _chunk(tmp_path)
    mask = np.full((20, 20), LAND_CODE)
    mask[0, 10:] = LAKE_CODE
    _write(paths["mask"], mask, FINE, "uint8", None)
    write_land_chunk(paths["reference"], paths["mask"], paths["population"], paths["land_mask"], paths["land_grid"],
                     block_size=7)
    grid = read_bands(paths["land_grid"])
    np.testing.assert_array_equal(grid[LAND_PIXELS], [[100, 90], [100, 100]])
    # A 0.001-degree pixel at 50 N is ~0.0079 km2.
    assert np.allclose(grid[LAND_AREA_KM2] / grid[LAND_PIXELS], 0.111 * 0.0715, rtol=0.01)


def test_design_depth_takes_each_pixels_geogunit_standard(tmp_path: Path) -> None:
    paths = _chunk(tmp_path)
    rp10, rp100 = np.full((20, 20), 5), np.full((20, 20), 40)
    rp2 = np.full((20, 20), 0)
    rp10[:10, 5:10] = 30  # cell (0, 0)'s land: 50 pixels in the RP10 floodplain
    depths = {2: _depth(tmp_path / "rp2.tif", rp2), 10: _depth(tmp_path / "rp10.tif", rp10),
              100: _depth(tmp_path / "rp100.tif", rp100)}
    write_design_depth_chunk(depths, paths["geogunit"], paths["land_mask"], paths["population"],
                             design_rp={1: 10, 2: 100}, default_rp=2, threshold_cm=THRESHOLD_CM,
                             design_depth_path=tmp_path / "design.tif", floodplain_path=tmp_path / "floodplain.tif",
                             block_size=7)
    with rasterio.open(tmp_path / "design.tif") as src:
        design = src.read(1)
    np.testing.assert_array_equal(design[:10, :10], rp10[:10, :10])     # geogunit 1: RP10
    np.testing.assert_array_equal(design[10:, :10], rp100[10:, :10])    # geogunit 2: RP100
    np.testing.assert_array_equal(design[10:, 10:], rp2[10:, 10:])      # no geogunit: default RP
    np.testing.assert_allclose(read_bands(tmp_path / "floodplain.tif")[FLOODPLAIN], [[1.0, 0.0], [1.0, 0.0]])


def test_fractions_count_land_pixels_beyond_threshold_and_design_depth(tmp_path: Path) -> None:
    paths = _chunk(tmp_path)
    design = np.zeros((20, 20))
    design[:10, :10] = 50                       # cell (0, 0): all its land in the design floodplain
    event = np.zeros((20, 20))
    event[:10, :10] = 50                        # ... equal to the design depth: held
    event[:2, 5:10] = 60                        # 10 land pixels deeper: the defence fails there
    event[:10, :5] = 90                         # sea: not land, never exposed
    event[:10, 10:20] = 10                      # cell (0, 1): at the threshold, not flooded
    event[10:15, :10] = 30                      # cell (1, 0): 50 pixels flooded outside the floodplain
    write_exposure_fractions(_depth(tmp_path / "event.tif", event), {"SLR_0": _depth(tmp_path / "d.tif", design)},
                             paths["land_mask"], paths["population"], THRESHOLD_CM, tmp_path / "fr.tif", block_size=7)
    bands = read_bands(tmp_path / "fr.tif")
    np.testing.assert_allclose(bands[FLOODED], [[1.0, 0.0], [0.5, 0.0]])
    np.testing.assert_allclose(bands[defended_band("SLR_0")], [[0.2, 0.0], [0.5, 0.0]])
    np.testing.assert_allclose(bands[outside_band("SLR_0")], [[0.0, 0.0], [0.5, 0.0]])


def test_a_chunk_without_population_gives_empty_placeholders(tmp_path: Path) -> None:
    (tmp_path / "population.tif").write_bytes(b"")
    reference = _depth(tmp_path / "reference.tif", np.zeros((20, 20)))
    write_land_chunk(reference, reference, tmp_path / "population.tif", tmp_path / "lm.tif", tmp_path / "lg.tif", 7)
    write_exposure_fractions(reference, {"SLR_0": reference}, tmp_path / "lm.tif", tmp_path / "population.tif",
                             THRESHOLD_CM, tmp_path / "fr.tif", block_size=7)
    assert all((tmp_path / n).stat().st_size == 0 for n in ("lm.tif", "lg.tif", "fr.tif"))


def test_design_return_period_snaps_the_flopros_standard_up_to_a_modelled_one() -> None:
    flopros = pd.DataFrame({"Coastal": [10.0, None, None, 5000.0], "Riverine": [None, 30.0, None, None]},
                           index=[1, 2, 3, 4])
    assert design_return_periods(flopros, [2, 10, 100, 1000], default_rp=2) == {1: 10, 2: 100, 3: 2, 4: 1000}
    assert snap_return_period(2, [5, 10]) == 5


def test_measures_spread_people_evenly_over_land_and_avoid_reduces_to_its_reference_without_growth() -> None:
    pop, land = np.array([100.0, 50.0]), np.array([100.0, 50.0])
    floodplain = np.array([0.4, 0.0])
    defended = {"existing": np.array([0.4, 0.2]), "design": np.array([0.0, 0.2])}
    outside = np.array([0.1, 0.2])
    amount, capacity = retreat_amount_and_capacity(pop, floodplain, land)
    share = amount.sum() / capacity.sum()                   # 40 people over 110 safe pixels
    np.testing.assert_allclose(protect_exposure(defended["existing"], pop), [40.0, 10.0])
    np.testing.assert_allclose(relocated_exposure(outside, pop, land, share),
                               [10.0 + 10.0 * share, 10.0 + 10.0 * share])
    for g in (0.5, 1.0):
        np.testing.assert_allclose(avoid_exposure(defended["existing"], outside, pop, land, share, g),
                                   g * protect_exposure(defended["existing"], pop))
    grown = avoid_exposure(defended["design"], outside, pop, land, share, 1.5)
    assert (grown < 1.5 * protect_exposure(defended["design"], pop) + 0.5 * relocated_exposure(outside, pop, land, share)
            + 1e-12).all()
    assert (grown > protect_exposure(defended["design"], pop)).all()
