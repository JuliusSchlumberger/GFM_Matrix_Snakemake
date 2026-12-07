"""Lake/river ground (src/lake_river_surface.py), its tile I/O, and the eikonal standing on it."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import rasterio
import yaml
from affine import Affine
from rasterio.fill import fillnodata
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
matplotlib.use("Agg")
from eikonal_runner import compute_tile_lake_river_surface  # noqa: E402
from flood_model import flood_depth_dense  # noqa: E402
from lake_river_surface import (  # noqa: E402
    MASK_NODATA_CODE, OCEAN_CODE, RIVER_CODE, _tree_isotonic, lake_river_surface, water_surface,
)
from pipeline_plots import plot_lake_river_surface_quicklook  # noqa: E402
from rasters import (  # noqa: E402
    decode_dem_cm, grid_spacing_m, read_lake_river_entry, read_lake_river_surface, save_lake_river_surface,
)

LAND, OCEAN, LAKE, RIVER = 0, 1, 2, 3
CELL_M = 30.0
MSL_M = 0.55
SETTINGS = {"bank_search_px": 200, "smooth_window_m": 500.0, "mouth_efold_m": 2000.0}
TRANSFORM = Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)


def _surface(dem, mask, msl, method, **override):
    surface, _, info = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **{**SETTINGS, "method": method, **override})
    return surface, info


def _ridge_tile() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Land rising inland with a ridge wider than the 500 m window (a sill in the filled surface),
    # a river from the sea through it, and a lake not connected to the sea.
    shape = (40, 140)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[:, :10] = OCEAN
    mask[20, 10:130] = RIVER
    mask[5:8, 132:138] = LAKE
    dem = np.broadcast_to(0.8 + 0.03 * np.arange(shape[1]), shape).astype(np.float32)
    dem[:, 60:90] += 4.0
    dem[mask != LAND] = 0.0  # extract_dem.py flat-fills water
    return dem, mask, np.full(shape, MSL_M, dtype=np.float32)


def test_monotone_channel_never_falls_going_upstream_where_the_filled_one_has_a_sill() -> None:
    dem, mask, msl = _ridge_tile()
    filled, _ = _surface(dem, mask, msl, "filled")
    monotone, info = _surface(dem, mask, msl, "monotone")
    assert np.diff(filled[20, 10:130]).min() < -1.0
    assert np.diff(monotone[20, 10:130]).min() >= -1e-6
    assert info["n_lake_river_sea_connected"] == 120
    assert info["n_lake_river_lowered"] > 0 and info["n_lake_river_raised"] > 0


def test_monotone_mouth_sits_at_local_msl_and_no_cell_below_it() -> None:
    dem, mask, msl = _ridge_tile()
    monotone, _ = _surface(dem, mask, msl, "monotone")
    water = np.isin(mask, (LAKE, RIVER))
    assert np.isclose(monotone[20, 10], MSL_M, atol=1e-5)
    assert (monotone[water] >= MSL_M - 1e-6).all()


def test_unconnected_lake_keeps_the_filled_surface_and_other_cells_are_nan() -> None:
    dem, mask, msl = _ridge_tile()
    filled, _ = _surface(dem, mask, msl, "filled")
    for method in ("carved", "monotone"):
        surface, _ = _surface(dem, mask, msl, method)
        lake = mask == LAKE
        np.testing.assert_array_equal(surface[lake], filled[lake])
        assert np.isnan(surface[~np.isin(mask, (LAKE, RIVER))]).all()


def test_monotone_is_the_least_squares_fit_along_a_single_channel() -> None:
    # Floor far below and an anchor confined to the mouth cell leave the isotonic fit itself.
    dem, mask, _ = _ridge_tile()
    low_msl = np.full(mask.shape, -100.0, dtype=np.float32)
    filled, _ = _surface(dem, mask, low_msl, "filled")
    monotone, _ = _surface(dem, mask, low_msl, "monotone", mouth_efold_m=1e-6)
    f = filled[20, 10:130].astype(np.float64)
    expected = IsotonicRegression().fit_transform(np.arange(f.size), f)
    np.testing.assert_allclose(monotone[20, 11:130], expected[1:], atol=1e-5)


def test_sea_distance_is_the_channel_path_from_the_mouth_and_nan_off_sea_connected_water() -> None:
    dem, mask, msl = _ridge_tile()
    _, distance, _ = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone")
    np.testing.assert_allclose(distance[20, 10:130], CELL_M * np.arange(120), rtol=1e-6)
    on_channel = np.zeros(mask.shape, dtype=bool)
    on_channel[20, 10:130] = True
    assert np.isnan(distance[~on_channel]).all()


def _inland_tile() -> tuple[np.ndarray, ...]:
    # The ridge tile without its sea: the river crosses the west edge from a lower-hop neighbour,
    # whose sea-connected surface and distance cover the first 10 columns.
    dem, mask, msl = _ridge_tile()
    mask[:, :10] = LAND
    dem[:, :10] = 0.8 + 0.03 * np.arange(10)
    mask[20, :10] = RIVER
    dem[20, :10] = 0.0
    entry = np.full(mask.shape, np.nan, dtype=np.float32)
    entry[20, :10] = 0.9 + 0.01 * np.arange(10)
    entry[19, :10] = 0.1  # on land here: ignored
    entry_distance = np.where(np.isfinite(entry), 4000.0 + CELL_M * np.arange(mask.shape[1]), np.nan)
    return dem, mask, msl, entry, entry_distance.astype(np.float32)


def test_a_channel_entering_from_a_lower_hop_neighbour_starts_on_its_surface_and_never_falls_upstream() -> None:
    dem, mask, msl, entry, entry_distance = _inland_tile()
    filled, _ = _surface(dem, mask, msl, "filled")
    alone, alone_distance, _ = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone")
    np.testing.assert_array_equal(alone, filled)
    assert np.isnan(alone_distance).all() and np.diff(filled[20, :130]).min() < -1.0
    rooted, distance, info = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone",
                                                entry_m=entry, entry_sea_distance_m=entry_distance)
    assert info["n_lake_river_entry_cells"] == 1  # only the outermost column is an entry
    assert np.isclose(rooted[20, 0], entry[20, 0])
    assert np.diff(rooted[20, :130]).min() >= -1e-6 and (rooted[20, :130] >= entry[20, 0] - 1e-6).all()
    np.testing.assert_allclose(distance[20, :130], entry_distance[20, 0] + CELL_M * np.arange(130), rtol=1e-6)
    np.testing.assert_array_equal(rooted[mask == LAKE], filled[mask == LAKE])
    with_filled, _, _ = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="filled",
                                           entry_m=entry, entry_sea_distance_m=entry_distance)
    np.testing.assert_array_equal(with_filled, filled)


def test_a_same_hop_entry_starts_a_channel_with_no_other_way_to_the_sea_as_a_lower_one_does() -> None:
    dem, mask, msl, entry, entry_distance = _inland_tile()
    lower, lower_distance, _ = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone",
                                                  entry_m=entry, entry_sea_distance_m=entry_distance)
    same, same_distance, info = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone",
                                                   same_hop_entry_m=entry, same_hop_entry_sea_distance_m=entry_distance)
    assert info["n_lake_river_entry_cells"] == 0 and info["n_lake_river_same_hop_entry_cells"] == 1
    np.testing.assert_array_equal(same, lower)
    np.testing.assert_array_equal(same_distance, lower_distance)


@pytest.mark.parametrize("root", ["sea", "lower_partner"])
def test_a_same_hop_entry_leaves_a_channel_that_reaches_the_sea_otherwise_alone(root: str) -> None:
    # The river runs on to the east edge, where a same-hop partner's surface stands far above its banks.
    if root == "sea":
        dem, mask, msl = _ridge_tile()
        entry = {}
    else:
        dem, mask, msl, entry_m, entry_distance = _inland_tile()
        entry = {"entry_m": entry_m, "entry_sea_distance_m": entry_distance}
    mask[20, 130:] = RIVER
    dem[20, 130:] = 0.0
    side = np.full(mask.shape, np.nan, dtype=np.float32)
    side[20, -1] = 8.0
    side_distance = np.where(np.isfinite(side), 9000.0, np.nan).astype(np.float32)
    alone, alone_distance, _ = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone",
                                                  **entry)
    same, same_distance, info = lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone",
                                                   **entry, same_hop_entry_m=side, same_hop_entry_sea_distance_m=side_distance)
    assert info["n_lake_river_same_hop_entry_cells"] == 0 and np.nanmax(alone[20]) < side[20, -1]
    np.testing.assert_array_equal(same, alone)
    np.testing.assert_array_equal(same_distance, alone_distance)


def test_same_hop_entries_need_their_sea_distance() -> None:
    dem, mask, msl, entry, _ = _inland_tile()
    with pytest.raises(ValueError, match="same_hop_entry_m and same_hop_entry_sea_distance_m together"):
        lake_river_surface(dem, mask, msl, CELL_M, CELL_M, **SETTINGS, method="monotone", same_hop_entry_m=entry)


def _fit(f, parent, depth) -> np.ndarray:
    return _tree_isotonic(np.asarray(f, dtype=np.float64), np.argsort(-np.asarray(depth), kind="stable"),
                          np.asarray(parent, dtype=np.int64))


def test_tree_isotonic_matches_sklearn_on_chains_and_a_quadratic_program_on_trees() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(2, 60))
        f = rng.normal(size=n).cumsum() * 0.3 + rng.normal(size=n)
        z = _fit(f, [-1] + list(range(n - 1)), range(n))
        np.testing.assert_allclose(z, IsotonicRegression().fit_transform(np.arange(n), f), atol=1e-9)
    for _ in range(60):
        n = int(rng.integers(3, 14))
        parent = [-1] + [int(rng.integers(0, i)) for i in range(1, n)]
        depth = [0] * n
        for i in range(1, n):
            depth[i] = depth[parent[i]] + 1
        f = rng.normal(size=n)
        z = _fit(f, parent, depth)
        assert all(z[i] >= z[parent[i]] - 1e-12 for i in range(1, n))
        constraints = [{"type": "ineq", "fun": (lambda x, i=i: x[i] - x[parent[i]])} for i in range(1, n)]
        qp = minimize(lambda x: ((x - f) ** 2).sum(), np.full(n, f.mean()), constraints=constraints,
                      method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
        assert ((z - f) ** 2).sum() <= qp.fun + 1e-7


def test_carved_lies_below_filled_and_never_falls_going_upstream() -> None:
    dem, mask, msl = _ridge_tile()
    filled, _ = _surface(dem, mask, msl, "filled")
    carved, _ = _surface(dem, mask, msl, "carved")
    river = mask == RIVER
    assert (carved[river] <= filled[river] + 1e-6).all()
    assert np.diff(carved[20, 10:130]).min() >= -1e-6


def test_msl_method_puts_lakes_and_rivers_on_the_local_msl() -> None:
    dem, mask, _ = _ridge_tile()
    msl = np.broadcast_to(np.linspace(0.2, 0.9, mask.shape[1]), mask.shape).astype(np.float32)
    surface, info = _surface(dem, mask, msl, "msl")
    water = np.isin(mask, (LAKE, RIVER))
    np.testing.assert_array_equal(surface[water], msl[water])
    assert np.isnan(surface[~water]).all() and info["n_lake_river_at_msl"] == int(water.sum())


def test_unknown_method_is_refused() -> None:
    dem, mask, msl = _ridge_tile()
    with pytest.raises(ValueError, match="not in"):
        _surface(dem, mask, msl, "smoothed")


def _wide_lake(shape: tuple[int, int], frame_px: int) -> tuple[np.ndarray, np.ndarray]:
    # Lake inside a land frame; banks rise from 1 m in the west to 3 m in the east.
    mask = np.full(shape, LAND, dtype=np.uint8)
    mask[frame_px:-frame_px, frame_px:-frame_px] = LAKE
    dem = np.broadcast_to(np.linspace(1.0, 3.0, shape[1]), shape).astype(np.float32)
    dem[mask == LAKE] = 0.0
    return dem, mask


def test_lake_beyond_interpolation_reach_is_flat_near_its_lowest_shore_and_reached_water_unchanged() -> None:
    dem, mask = _wide_lake((40, 60), 3)
    out, _ = _surface(dem, mask, np.full(mask.shape, -10.0, dtype=np.float32), "filled", bank_search_px=5,
                      smooth_window_m=1.0)
    lake = mask == LAKE
    assert np.isfinite(out[lake]).all()
    interior = out[15:25, 15:45]                                # > 10 px from every bank
    assert np.ptp(interior) == 0.0 and 1.0 <= interior[0, 0] <= 1.2
    src = np.where(mask == LAND, dem, np.nan).astype(np.float32)
    plain = fillnodata(src, mask=(~np.isnan(src)).astype(np.uint8), max_search_distance=5)
    reached = lake & np.isfinite(plain)
    np.testing.assert_array_equal(out[reached], plain[reached])


def test_water_surface_takes_lakes_and_rivers_from_their_surface_and_the_sea_from_msl() -> None:
    dem, mask, msl = _ridge_tile()
    monotone, _ = _surface(dem, mask, msl, "monotone")
    ground = water_surface(msl, mask, monotone)
    water = np.isin(mask, (LAKE, RIVER))
    assert ground.dtype == np.float32
    np.testing.assert_array_equal(ground[water], monotone[water])
    np.testing.assert_array_equal(ground[~water], msl[~water])
    monotone[20, 50] = np.nan
    with pytest.raises(ValueError, match="without a surface"):
        water_surface(msl, mask, monotone)


def _write(path: Path, arr: np.ndarray, dtype: str, nodata) -> None:
    with rasterio.open(path, "w", driver="GTiff", dtype=dtype, count=1, height=arr.shape[0], width=arr.shape[1],
                       transform=TRANSFORM, crs="EPSG:4326", nodata=nodata) as dst:
        dst.write(arr.astype(dtype), 1)


def _tile_files(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    dem, mask, _ = _ridge_tile()
    _write(tmp_path / "dem.tif", np.round(dem * 100), "int16", -9999)
    _write(tmp_path / "mask.tif", mask, "uint8", None)
    return tmp_path / "dem.tif", tmp_path / "mask.tif", mask


MSL_STATIONS = (np.array([[9.9, 49.9], [10.1, 50.1]]), np.full(2, MSL_M))


def test_tile_surface_is_the_surface_of_the_decoded_dem_on_the_solver_grid(tmp_path: Path) -> None:
    dem_path, mask_path, mask = _tile_files(tmp_path)
    settings = {**SETTINGS, "method": "monotone"}
    surface, _, info = compute_tile_lake_river_surface(dem_path, mask_path, MSL_STATIONS, k=2, idw_power=3.0,
                                                       settings=settings)
    with rasterio.open(dem_path) as src:
        dem = decode_dem_cm(src.read(1))
    expected, _, _ = lake_river_surface(dem, mask, np.full(mask.shape, MSL_M, dtype=np.float32),
                                     *grid_spacing_m(TRANSFORM, "EPSG:4326", mask.shape[0]), **settings)
    assert surface.dtype == np.float32 and info["n_lake_river_sea_connected"] == 120
    np.testing.assert_allclose(surface, expected, atol=1e-6)


def test_saved_surface_reads_back_and_other_settings_or_grids_are_refused(tmp_path: Path) -> None:
    dem_path, mask_path, mask = _tile_files(tmp_path)
    settings = {**SETTINGS, "method": "monotone"}
    surface, sea_distance, _ = compute_tile_lake_river_surface(dem_path, mask_path, MSL_STATIONS, k=2, idw_power=3.0,
                                                               settings=settings)
    out = tmp_path / "lake_river_surface.tif"
    save_lake_river_surface(dem_path, surface, sea_distance, out, {"driver": "GTiff", "compression": "zstd", "predictor": 3},
                            settings)
    back = read_lake_river_surface(out, {**settings, "bank_search_px": 200.0}, transform=TRANSFORM, shape=mask.shape)
    np.testing.assert_array_equal(back, surface)
    with pytest.raises(ValueError, match="rerun compute_lake_river_surface"):
        read_lake_river_surface(out, {**settings, "method": "filled"}, transform=TRANSFORM, shape=mask.shape)
    with pytest.raises(ValueError, match="not on its DEM's grid"):
        read_lake_river_surface(out, settings, transform=TRANSFORM, shape=(mask.shape[0] + 1, mask.shape[1]))


def _write_on(path: Path, arr: np.ndarray, dtype: str, nodata, transform: Affine) -> None:
    with rasterio.open(path, "w", driver="GTiff", dtype=dtype, count=1, height=arr.shape[0], width=arr.shape[1],
                       transform=transform, crs="EPSG:4326", nodata=nodata) as dst:
        dst.write(arr.astype(dtype), 1)


def _split_ridge_tiles(tmp_path: Path, settings: dict) -> tuple[Path, Path, np.ndarray]:
    # The ridge tile cut into a hop-0 tile (columns 0-59, with the sea) and a hop-1 tile (60-139,
    # no sea) touching it; returns the hop-0 surface file, the hop-1 directory, its mask.
    dem, mask, _ = _ridge_tile()
    paths = []
    for name, cols in (("hop0", slice(0, 60)), ("hop1", slice(60, 140))):
        d = tmp_path / name
        d.mkdir()
        transform = TRANSFORM * Affine.translation(cols.start, 0)
        _write_on(d / "dem.tif", np.round(dem[:, cols] * 100), "int16", -9999, transform)
        _write_on(d / "mask.tif", mask[:, cols], "uint8", None, transform)
        paths.append(d)
    surface, distance, _ = compute_tile_lake_river_surface(paths[0] / "dem.tif", paths[0] / "mask.tif", MSL_STATIONS,
                                                           k=2, idw_power=3.0, settings=settings)
    save_lake_river_surface(paths[0] / "dem.tif", surface, distance, paths[0] / "lake_river_surface.tif",
                            {"driver": "GTiff", "compression": "zstd", "predictor": 3}, settings)
    return paths[0] / "lake_river_surface.tif", paths[1], mask[:, 60:140]


def test_hop1_tile_channel_continues_the_hop0_partners_surface_and_distance(tmp_path: Path) -> None:
    settings = {**SETTINGS, "method": "monotone"}
    partner, d, mask = _split_ridge_tiles(tmp_path, settings)
    alone, alone_distance, _ = compute_tile_lake_river_surface(d / "dem.tif", d / "mask.tif", MSL_STATIONS, k=2,
                                                               idw_power=3.0, settings=settings)
    surface, distance, info = compute_tile_lake_river_surface(d / "dem.tif", d / "mask.tif", MSL_STATIONS, k=2,
                                                              idw_power=3.0, settings=settings,
                                                              partner_surface_paths=[partner])
    with rasterio.open(partner) as src:
        partner_surface, partner_distance = src.read(1), src.read(2)
    assert np.isnan(alone_distance).all() and np.diff(alone[20, :70]).min() < -1.0
    assert info["n_lake_river_entry_cells"] == 1
    assert np.isclose(surface[20, 0], partner_surface[20, 59]) and np.diff(surface[20, :70]).min() >= -1e-6
    steps = np.diff(np.concatenate([partner_distance[20, 10:60], distance[20, 0:70]]))
    np.testing.assert_allclose(steps, steps[0], rtol=1e-4)
    np.testing.assert_array_equal(surface[mask == LAKE], alone[mask == LAKE])


def test_a_same_hop_partner_surface_starts_only_a_channel_its_side_cuts_off_from_the_sea(tmp_path: Path) -> None:
    settings = {**SETTINGS, "method": "monotone"}
    partner, d, _ = _split_ridge_tiles(tmp_path, settings)
    tile = (d / "dem.tif", d / "mask.tif", MSL_STATIONS)
    kw = {"k": 2, "idw_power": 3.0, "settings": settings}
    lower = compute_tile_lake_river_surface(*tile, **kw, partner_surface_paths=[partner])
    same = compute_tile_lake_river_surface(*tile, **kw, same_hop_surface_paths=[partner])
    both = compute_tile_lake_river_surface(*tile, **kw, partner_surface_paths=[partner], same_hop_surface_paths=[partner])
    assert same[2]["n_lake_river_same_hop_entry_cells"] == 1 and both[2]["n_lake_river_same_hop_entry_cells"] == 0
    for got in (same, both):
        np.testing.assert_array_equal(got[0], lower[0])
        np.testing.assert_array_equal(got[1], lower[1])


def test_a_second_same_hop_round_starts_a_channel_two_tiles_from_the_sea(tmp_path: Path) -> None:
    # The ridge tile cut into three tiles of one hop: x (columns 0-39, with the sea), y (40-79), z (80-139).
    settings = {**SETTINGS, "method": "monotone"}
    dem, mask, _ = _ridge_tile()
    folders = {}
    for name, cols in (("x", slice(0, 40)), ("y", slice(40, 80)), ("z", slice(80, 140))):
        folders[name] = tmp_path / name
        folders[name].mkdir()
        transform = TRANSFORM * Affine.translation(cols.start, 0)
        _write_on(folders[name] / "dem.tif", np.round(dem[:, cols] * 100), "int16", -9999, transform)
        _write_on(folders[name] / "mask.tif", mask[:, cols], "uint8", None, transform)

    def surface(name: str, stage: str, same: list[Path]) -> tuple[Path, np.ndarray, np.ndarray]:
        d = folders[name]
        ground, distance, _ = compute_tile_lake_river_surface(d / "dem.tif", d / "mask.tif", MSL_STATIONS, k=2,
                                                              idw_power=3.0, settings=settings,
                                                              same_hop_surface_paths=same)
        save_lake_river_surface(d / "dem.tif", ground, distance, d / f"{stage}.tif",
                                {"driver": "GTiff", "compression": "zstd", "predictor": 3}, settings)
        return d / f"{stage}.tif", ground, distance

    first = {name: surface(name, "first", [])[0] for name in folders}
    second_y, y_ground, y_distance = surface("y", "second", [first["x"], first["z"]])
    _, _, one_round = surface("z", "second", [first["y"]])
    _, z_ground, two_rounds = surface("z", "final", [second_y])
    river = mask[:, 80:140] == RIVER
    assert np.isnan(one_round[river]).all() and np.isfinite(two_rounds[river]).all()
    assert np.isclose(z_ground[20, 0], y_ground[20, -1]) and np.diff(z_ground[20, :50]).min() >= -1e-6
    assert np.isclose(two_rounds[20, 0] - y_distance[20, -1], two_rounds[20, 1] - two_rounds[20, 0], rtol=1e-4)


def test_partner_entries_take_the_sea_connected_cell_across_the_side_the_lowest_and_refuse_others(
        tmp_path: Path) -> None:
    settings = {**SETTINGS, "method": "monotone"}
    partner, d, mask = _split_ridge_tiles(tmp_path, settings)
    with rasterio.open(d / "dem.tif") as src:
        grid = {"transform": src.transform, "shape": (src.height, src.width), "crs": src.crs}
    with rasterio.open(partner) as src:
        profile, surface, distance, tags = src.profile, src.read(1), src.read(2), src.tags()
    lowered = tmp_path / "lowered.tif"
    with rasterio.open(lowered, "w", **profile) as dst:
        dst.write(surface - 0.25, 1)
        dst.write(distance, 2)
        dst.update_tags(**tags)
    level, sea_distance = read_lake_river_entry([partner, lowered], settings, **grid)
    dx_m, _ = grid_spacing_m(grid["transform"], grid["crs"], grid["shape"][0])
    assert np.isfinite(level).sum() == 1
    assert np.isclose(level[20, 0], surface[20, 59] - 0.25, atol=1e-6)
    assert np.isclose(sea_distance[20, 0], distance[20, 59] + dx_m, rtol=1e-6)
    with pytest.raises(ValueError, match="rerun compute_lake_river_surface"):
        read_lake_river_entry([partner], {**settings, "method": "carved"}, **grid)
    single_band = tmp_path / "single_band.tif"
    with rasterio.open(single_band, "w", **{**profile, "count": 1}) as dst:
        dst.write(surface, 1)
        dst.update_tags(**tags)
    with pytest.raises(ValueError, match="rerun compute_lake_river_surface"):
        read_lake_river_entry([single_band], settings, **grid)


def test_storm_tide_stops_where_the_river_surface_rises_above_it() -> None:
    # A river through high land, a low pocket beside its upper reach: on a flat MSL channel the
    # storm tide runs up the river into the pocket; on a channel rising above it, it stops.
    mask = np.zeros((7, 40), dtype=np.int8)
    mask[:, 0] = OCEAN
    mask[3, 1:] = RIVER
    dem = np.full(mask.shape, 5.0, dtype=np.float32)
    dem[1:3, 30:36] = 1.0
    rows, cols = np.nonzero(mask == OCEAN)
    common = dict(seed_rows=rows, seed_cols=cols, seed_values=np.full(rows.size, 1.5), cell_dx_m=CELL_M,
                  cell_dy_m=CELL_M)
    flat = np.zeros(mask.shape, dtype=np.float32)
    rising = flat.copy()
    rising[3, 1:] = np.linspace(0.0, 3.0, 39)
    friction = np.full(mask.shape, 1e-6, dtype=np.float32)
    on_flat, _ = flood_depth_dense(dem, mask, friction, TRANSFORM, water_surface_m=flat, **common)
    on_rising, _ = flood_depth_dense(dem, mask, friction, TRANSFORM, water_surface_m=rising, **common)
    pocket = dem == 1.0
    assert (on_flat[pocket] > 0.4).all() and (on_rising[pocket] == 0.0).all()
    assert on_rising[3, 1] > 1.4 and (on_rising[3, 1:][rising[3, 1:] > 1.5] == 0.0).all()


def test_quicklook_renders_the_surface_and_its_height_above_msl(tmp_path: Path) -> None:
    dem, mask, msl = _ridge_tile()
    monotone, _ = _surface(dem, mask, msl, "monotone")
    out = tmp_path / "lake_river_surface.png"
    plot_lake_river_surface_quicklook(monotone, msl, mask == LAND, out, "compute_lake_river_surface | test")
    assert out.stat().st_size > 10_000


def test_config_mask_codes_and_the_catalog_mask_nodata_equal_the_src_constants() -> None:
    config_dir = Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config"
    tile_generation = yaml.safe_load((config_dir / "config.yml").read_text(encoding="utf-8"))["tile_generation"]
    catalog = yaml.safe_load((config_dir / "data_catalog_gfm.yml").read_text(encoding="utf-8"))
    assert (tile_generation["ocean_code"], tile_generation["river_code"]) == (OCEAN_CODE, RIVER_CODE)
    assert catalog["deltadtm_mask"]["nodata"] == MASK_NODATA_CODE
