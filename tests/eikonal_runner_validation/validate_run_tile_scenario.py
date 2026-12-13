"""Cover every outcome of eikonal_runner's first solve and update on synthetic touching tiles.

Outcomes: hop-0 solve, no stations, an update raised by a higher partner or left unchanged,
hop-1 seeded across the shared side, hop-1 with a missing partner output (fails, nothing
written) or an all-dry one (zero raster), OOM pre-marked, MemoryError during the solve; also
staged-boundaries cleanup.
"""

import os
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from affine import Affine
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import eikonal_runner  # noqa: E402
from boundaries import BOUNDARIES_FILENAME, STATION_INDEX, save_tile_boundaries  # noqa: E402
from eikonal_runner import (  # noqa: E402
    NO_STATIONS_REASON,
    NO_UPSTREAM_FLOODING_REASON,
    TileOutOfMemoryError,
    TileScenarioRunner,
    compute_tile_lake_river_surface,
    mark_tile_oom,
    run_tile_event,
)
from output_paths import STATIC_EVENT  # noqa: E402
from rasters import decode_dem_cm, decode_waterdepth_cm, encode_dem_cm, encode_friction_int16, save_lake_river_surface  # noqa: E402

D, M, N = 0.0003, 10, 12
SCN, SLR = "RP100_SLR_0", "SLR_0"
FLOODING = {"knn": 5, "idw_power": 2.0, "waterlevel_epsilon_m": 0.03,
            "friction_scale_factor": 1.0, "model": "eikonal", "friction_source": "landcover",
            "uniform_attenuation_m_per_km": 0.2, "water_friction": 0.0002, "exchange_tolerance_m": 0.01,
            "slr_propagation": "attenuated",
            "volume_cap": {"enabled": False},
            "lake_river_surface": {"method": "monotone", "bank_search_px": 200, "smooth_window_m": 500.0,
                                   "mouth_efold_m": 2000.0}}
ZERO_MSL = (np.zeros((1, 2)), np.zeros(1))


def _write_surface(d: Path) -> None:
    # As rule compute_lake_river_surface, on the local MSL at the DEM datum zero.
    settings = FLOODING["lake_river_surface"]
    surface, sea_distance, _ = compute_tile_lake_river_surface(d / "dem.tif", d / "mask.tif", ZERO_MSL, k=1,
                                                               idw_power=2.0, settings=settings)
    save_lake_river_surface(d / "dem.tif", surface, sea_distance, d / "lake_river_surface.tif",
                            {"driver": "GTiff", "compression": "zstd", "predictor": 3}, settings)


def _write_boundaries(d: Path, lonlat: list[tuple[float, float]], levels: dict[str, list[float]]) -> None:
    # A tile's boundaries.gpkg: one level column (m) per scenario name.
    save_tile_boundaries(gpd.GeoDataFrame(
        {STATION_INDEX: np.arange(len(lonlat), dtype=np.int32),
         **{scenario: np.asarray(v, dtype=float) for scenario, v in levels.items()}},
        geometry=gpd.GeoSeries([Point(x, y) for x, y in lonlat], crs="EPSG:4326"), crs="EPSG:4326",
    ), d / BOUNDARIES_FILENAME)


def _write_tile(root: Path, tid: int, x0: float, dem_m, mask, stations, y1: float = 50.0) -> box:
    d = root / "inputs" / str(tid) / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    tr = Affine(D, 0, x0, 0, -D, y1)
    for name, arr in (("dem.tif", encode_dem_cm(dem_m)), ("mask.tif", mask),
                      ("friction.tif", encode_friction_int16(np.full((M, N), 0.0005)))):
        with rasterio.open(d / name, "w", driver="GTiff", dtype="int16", count=1, height=M, width=N,
                           transform=tr, crs="EPSG:4326") as dst:
            dst.write(np.asarray(arr).astype(np.int16), 1)
    _write_surface(d)
    _write_boundaries(d, [(s[0], s[1]) for s in stations], {SCN: [s[2] for s in stations]})
    return box(x0, y1 - M * D, x0 + N * D, y1)


def _setup(root: Path) -> None:
    # One component: hop-0 tiles 1 and 5 (5 south of 1, its coast 1 m higher) and hop-1 tile 3 east
    # of 1, all touching; tiles 2 (no stations) and 4 are components of their own.
    ramp = np.tile(np.linspace(0.3, 1.5, N), (M, 1))
    mask = np.zeros((M, N), np.uint8)
    mask[:, :3] = 1
    dem = np.where(mask == 1, 0.0, ramp)
    geoms = {
        1: _write_tile(root, 1, 10.0, dem, mask, [(10.0002, 49.9985, 2.5)]),
        2: _write_tile(root, 2, 20.0, dem, mask, []),
        3: _write_tile(root, 3, 10.0 + N * D, np.tile(np.linspace(1.6, 3.0, N), (M, 1)), np.zeros((M, N), np.uint8), []),
        4: _write_tile(root, 4, 40.0, dem, mask, [(40.0002, 49.9985, 2.5)]),
        5: _write_tile(root, 5, 10.0, dem, mask, [(10.0002, 49.9985 - M * D, 3.5)], y1=50.0 - M * D),
    }
    gpd.GeoDataFrame({"tile_id": list(geoms), "hop_distance": [0, 0, 1, 0, 0], "component_id": [0, 1, 0, 2, 0]},
                     geometry=list(geoms.values()), crs="EPSG:4326").to_file(root / "tile_grid.gpkg", driver="GPKG")


def _runner_kwargs(root: Path, tid: int, model_outputs: str = "mo", **kw) -> dict:
    d = root / "inputs" / str(tid) / "inputs"
    mdt_path = root / "mdt_stations.nc"
    if not mdt_path.exists():  # local MSL at the DEM datum zero, as these synthetic tiles assume
        xr.Dataset({"MDT": ("stations", [0.0]), "SLR_baseline_offset": ("stations", [0.0])},
                   coords={"station_x_coordinate": ("stations", [0.0]),
                           "station_y_coordinate": ("stations", [0.0])}).to_netcdf(mdt_path)
    kw.setdefault("static_level_inputs", {"mdt_path": str(mdt_path), "convert_mdt": False})
    kw.setdefault("flooding_config", FLOODING)
    return dict(
        dem_path=str(d / "dem.tif"), mask_path=str(d / "mask.tif"), friction_path=str(d / "friction.tif"),
        lake_river_surface_path=str(d / "lake_river_surface.tif"), boundaries_path=str(d / BOUNDARIES_FILENAME),
        model_outputs=str(root / model_outputs), preprocessing_inputs_dir=str(root / "inputs"),
        tile_grid_path=str(root / "tile_grid.gpkg"), ocean_code=1, **kw,
    )


def _output(root: Path, tid: int, scenario: str = SCN, model_outputs: str = "mo", first_solve: bool = False) -> Path:
    results = root / model_outputs / str(tid) / "results"
    out = (results / "solve" if first_solve else results) / f"waterdepth_{scenario}.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _run(root: Path, tid: int, stage: str = "solve", **kw) -> tuple[dict, np.ndarray]:
    first = _output(root, tid, first_solve=True)
    out = first if stage == "solve" else _output(root, tid)
    res = run_tile_event(str(tid), "RP100", SLR, stage=stage, output_path=str(out), solve_path=str(first),
                         **_runner_kwargs(root, tid, **kw))
    with rasterio.open(out) as src:
        return res, src.read(1)


def _solve_and_update(root: Path, tid: int, **kw) -> np.ndarray:
    _run(root, tid, "solve", **kw)
    return _run(root, tid, "update", **kw)[1]


def test_a_tiles_own_parameter_equals_a_run_at_that_value(tmp_path) -> None:
    _setup(tmp_path)
    table = tmp_path / "tile_parameters.csv"
    table.write_text("tile_id,parameter,source\n1,40.0,best_per_tile\n")
    uniform = {**FLOODING, "friction_source": "uniform", "uniform_attenuation_m_per_km": 0.2}
    common = _run(tmp_path, 1, model_outputs="common", flooding_config=uniform)[1]
    own = _run(tmp_path, 1, model_outputs="own", flooding_config={**uniform, "tile_parameters": str(table)})[1]
    same = _run(tmp_path, 1, model_outputs="same",
                flooding_config={**uniform, "uniform_attenuation_m_per_km": 40.0})[1]
    assert np.array_equal(own, same) and not np.array_equal(own, common)


def test_all_outcomes() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _setup(root)
        scratch = root / "scratch"
        old_tmpdir = os.environ.get("TMPDIR")
        os.environ["TMPDIR"] = str(scratch)  # _stage_file_locally copies into $TMPDIR
        try:
            res, solved1 = _run(root, 1, stage_boundaries=True)
        finally:
            if old_tmpdir is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = old_tmpdir
        assert res["outcome"] == "solved" and "diagnostics" in res and res["solve_elapsed_s"] >= 0, res
        assert (solved1 > 0).sum() > 0
        assert (solved1[:, -1] > 0).all(), "tile 1 floods up to its side with tile 3"
        assert not any(p.is_file() for p in scratch.rglob("*")), "staged boundaries copy not removed"

        res, arr = _run(root, 2)
        assert res == {"outcome": "skip_no_inundation", "skip_reason": NO_STATIONS_REASON}, res
        assert (arr == 0).all()

        _, solved5 = _run(root, 5)
        res, final1 = _run(root, 1, "update")
        assert res["outcome"] == "updated", res
        assert (final1 >= solved1).all() and (final1[-1] > solved1[-1]).any(), "tile 5's higher water enters tile 1"
        res, final5 = _run(root, 5, "update")
        assert res == {"outcome": "unchanged"} and np.array_equal(final5, solved5), "tile 1 stands lower than tile 5"

        res, arr = _run(root, 3)
        assert res["outcome"] == "solved", res
        assert (arr[:, 0] > 0).all() and (arr[:, 0] > arr[:, -1]).all(), "hop-1 tile seeded across its side with tile 1"

        out1, out3 = _output(root, 1), _output(root, 3, first_solve=True)
        with rasterio.open(out1) as src:
            profile, wet1 = src.profile, src.read(1)
        out1.unlink()
        out3.unlink()
        with pytest.raises(FileNotFoundError) as exc:
            _run(root, 3)
        assert repr(str(out1)) in str(exc.value)  # the message lists the missing paths
        assert not out3.exists(), "a failed hop-1 solve must not write output"
        assert not (root / "mo" / "skipped_tiles" / f"3_{SCN}.txt").exists()

        with rasterio.open(out1, "w", **profile) as dst:
            dst.write(np.zeros_like(wet1), 1)
        res, arr = _run(root, 3)
        assert res == {"outcome": "skip_no_inundation", "skip_reason": NO_UPSTREAM_FLOODING_REASON}, res
        assert (arr == 0).all()

        mark_tile_oom(root / "mo" / "oom_tiles", "2", reason="test")
        out2 = _output(root, 2, first_solve=True)
        out2.unlink(missing_ok=True)
        with pytest.raises(TileOutOfMemoryError):
            _run(root, 2)
        assert not out2.exists(), "an OOM-marked tile must not write output"

        original = eikonal_runner.solve_tile

        def _oom(*a, **k):
            raise MemoryError

        eikonal_runner.solve_tile = _oom
        out4 = _output(root, 4, first_solve=True)
        try:
            with pytest.raises(TileOutOfMemoryError):
                _run(root, 4)
        finally:
            eikonal_runner.solve_tile = original
        assert not out4.exists(), "an out-of-memory solve must not write output"
        assert (root / "mo" / "oom_tiles" / "4.txt").exists(), "MemoryError must mark the tile OOM"


def test_the_volume_cap_applies_only_to_a_hop0_solve_from_the_coast(tmp_path, monkeypatch) -> None:
    _setup(tmp_path)
    calls = []
    monkeypatch.setattr(eikonal_runner, "build_volume_cap", lambda *a, **k: calls.append(a) or None)
    kw = dict(flooding_config={**FLOODING, "volume_cap": {"enabled": True, "velocity_m_s": 1.0}},
              hydrograph_path="hydrographs.nc")
    _run(tmp_path, 1, **kw)
    _run(tmp_path, 5, **kw)
    assert len(calls) == 2
    _run(tmp_path, 1, "update", **kw)
    _run(tmp_path, 3, **kw)
    assert len(calls) == 2


def test_surface_computed_with_other_settings_is_refused(tmp_path) -> None:
    _setup(tmp_path)
    other = {**FLOODING, "lake_river_surface": {**FLOODING["lake_river_surface"], "method": "filled"}}
    with pytest.raises(ValueError, match="rerun compute_lake_river_surface"):
        _run(tmp_path, 1, flooding_config=other)


def test_degree_grid_spacing_shrinks_east_west_with_latitude() -> None:
    from affine import Affine
    from rasters import grid_spacing_m

    one_arcsec = 1.0 / 3600.0
    dx0, dy0 = grid_spacing_m(Affine(one_arcsec, 0, 10.0, 0, -one_arcsec, 0.5), "EPSG:4326", 3600)
    dx60, dy60 = grid_spacing_m(Affine(one_arcsec, 0, 10.0, 0, -one_arcsec, 60.5), "EPSG:4326", 3600)
    assert 30.5 < dy0 < 31.0 and abs(dx0 - dy0) / dy0 < 0.01
    assert np.isclose(dx60 / dy60, np.cos(np.radians(60.0)), rtol=0.01)
    assert grid_spacing_m(Affine(2.0, 0, 5e5, 0, -2.0, 6e6), "EPSG:32631", 100) == (2.0, 2.0)


def test_projected_grid_takes_the_stations_nearest_in_space() -> None:
    # Two stations 60 km apart with different levels: every coast cell of a projected grid beside
    # one of them takes that one's level, for the storm-tide seeds and for the static level.
    from rasterio.warp import transform as warp_transform

    from flood_model import _idw_seed_values, static_level_grid

    for epsg, x0, y0 in ((26910, 560000.0, 4150000.0), (27700, 330000.0, 180000.0)):
        tr = Affine(10.0, 0, x0, 0, -10.0, y0)
        lon, lat = warp_transform(f"EPSG:{epsg}", "EPSG:4326", [x0 + 150, x0 + 60000], [y0 - 150, y0 + 60000])
        stations, values = np.column_stack([lon, lat]), np.array([2.0, 6.0])
        rows, cols = np.arange(30), np.full(30, 3)
        mask = np.zeros((30, 30), np.int8)
        mask[:, :3] = 1
        seeds = _idw_seed_values(rows, cols, tr, stations, values, 2, mask, 1, 3, f"EPSG:{epsg}")
        static = static_level_grid((30, 30), tr, stations, values, 2, 3, f"EPSG:{epsg}")
        assert np.allclose(seeds, 2.0, atol=0.01), (epsg, seeds.min(), seeds.max())
        assert np.allclose(static, 2.0, atol=0.01), (epsg, static.min(), static.max())


def test_projected_tile_is_seeded_at_the_nearest_station_level(tmp_path) -> None:
    from rasterio.warp import transform as warp_transform

    ramp = np.tile(np.linspace(0.3, 3.0, N), (M, 1))
    mask = np.zeros((M, N), np.uint8)
    mask[:, :3] = 1
    dem = np.where(mask == 1, 0.0, ramp)
    d = tmp_path / "inputs" / "1" / "inputs"
    d.mkdir(parents=True)
    tr = Affine(10.0, 0, 560000.0, 0, -10.0, 4150000.0)
    for name, arr in (("dem.tif", encode_dem_cm(dem)), ("mask.tif", mask),
                      ("friction.tif", encode_friction_int16(np.full((M, N), 0.0)))):
        with rasterio.open(d / name, "w", driver="GTiff", dtype="int16", count=1, height=M, width=N, transform=tr,
                           crs="EPSG:26910") as dst:
            dst.write(np.asarray(arr).astype(np.int16), 1)
    _write_surface(d)
    lon, lat = warp_transform("EPSG:26910", "EPSG:4326", [560010.0, 630000.0], [4149950.0, 4210000.0])
    _write_boundaries(d, list(zip(lon, lat)), {SCN: [2.5, 9.0]})
    gpd.GeoDataFrame({"tile_id": [1], "hop_distance": [0], "component_id": [0]},
                     geometry=[box(560000.0, 4149900.0, 560120.0, 4150000.0)],
                     crs="EPSG:26910").to_file(tmp_path / "tile_grid.gpkg", driver="GPKG")
    _, depth = _run(tmp_path, 1)
    level_cm = np.where(depth > 0, depth, 0)[:, 3:].max() + int(round(dem[0, 3] * 100))
    assert abs(level_cm / 100.0 - 2.5) < 0.1, level_cm


def test_one_runner_writes_what_separate_runs_write(tmp_path) -> None:
    _setup(tmp_path)
    d = tmp_path / "inputs" / "1" / "inputs"
    scenarios = {"RP100_SLR_0": [2.5], "RP100_SLR_500": [3.0], "RP10_SLR_0": [1.8]}
    _write_boundaries(d, [(10.0002, 49.9985)], scenarios)
    with TileScenarioRunner("1", **_runner_kwargs(tmp_path, 1, model_outputs="shared")) as runner:
        for scenario in scenarios:
            rp, slr = scenario.split("_", 1)
            runner.solve(rp, slr, str(_output(tmp_path, 1, scenario, "shared", first_solve=True)))
    for scenario in scenarios:
        rp, slr = scenario.split("_", 1)
        out = _output(tmp_path, 1, scenario, "alone", first_solve=True)
        run_tile_event("1", rp, slr, stage="solve", output_path=str(out),
                       **_runner_kwargs(tmp_path, 1, model_outputs="alone"))
        shared = _output(tmp_path, 1, scenario, "shared", first_solve=True)
        with rasterio.open(out) as alone, rasterio.open(shared) as both:
            assert np.array_equal(alone.read(), both.read()) and alone.profile == both.profile, scenario


def test_an_output_older_than_what_it_was_solved_from_is_not_current(tmp_path) -> None:
    _setup(tmp_path)
    for tid in (1, 5):
        _run(tmp_path, tid)
    _run(tmp_path, 1, "update")
    _run(tmp_path, 3)
    first1, final1, first5, first3 = (_output(tmp_path, 1, first_solve=True), _output(tmp_path, 1),
                                      _output(tmp_path, 5, first_solve=True), _output(tmp_path, 3, first_solve=True))
    newer = first3.stat().st_mtime + 10.0
    with TileScenarioRunner("3", **_runner_kwargs(tmp_path, 3)) as runner:
        assert runner.output_current(first3, "RP100", SLR, update=False)
        os.utime(final1, (newer, newer))
        assert not runner.output_current(first3, "RP100", SLR, update=False)  # a lower-hop final is newer
    with TileScenarioRunner("1", **_runner_kwargs(tmp_path, 1)) as runner:
        assert runner.output_current(first1, "RP100", SLR, update=False)  # hop 0: solved from its coast
        os.utime(final1, (newer, newer))
        assert runner.output_current(final1, "RP100", SLR, update=True)
        os.utime(first5, (newer + 10, newer + 10))
        assert not runner.output_current(final1, "RP100", SLR, update=True)  # a same-hop first solve is newer


def test_a_truncated_output_is_unreadable_and_any_other_error_raises(tmp_path, monkeypatch) -> None:
    path = tmp_path / "waterdepth.tif"
    with rasterio.open(path, "w", driver="GTiff", dtype="int16", count=1, height=64, width=64, crs="EPSG:4326",
                       transform=Affine(0.001, 0, 10.0, 0, -0.001, 50.0)) as dst:
        dst.write(np.ones((64, 64), dtype=np.int16), 1)
    assert eikonal_runner.output_readable(path)
    assert not eikonal_runner.output_readable(tmp_path / "missing.tif")
    truncated = tmp_path / "truncated.tif"
    truncated.write_bytes(path.read_bytes()[:200])  # a job killed mid-write
    assert not eikonal_runner.output_readable(truncated)

    def broken(*args, **kwargs):
        raise TypeError("a bug, not a truncated file")

    monkeypatch.setattr(eikonal_runner.rasterio, "open", broken)
    with pytest.raises(TypeError):
        eikonal_runner.output_readable(path)


def _static_inputs(root: Path, slr_m: float) -> dict:
    # Scenario files of one station: total level 2 m at SLR_0, 2 m + slr_m at SLR_1000 (the fingerprint).
    for name, level in (("SLR_0", 2.0), ("SLR_1000", 2.0 + slr_m)):
        xr.Dataset({f"wl_{name}": ("stations", [level])},
                   coords={"station_x_coordinate": ("stations", [0.0]),
                           "station_y_coordinate": ("stations", [0.0])}).to_netcdf(root / f"RP100_{name}.nc")
    kw = _runner_kwargs(root, 1)["static_level_inputs"]
    return {**kw, "waterlevel_nc_dir": str(root), "nc_filename_template": "{return_period}_{waterlevel_name}.nc",
            "nc_variable_template": "wl_{waterlevel_name}"}


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return decode_waterdepth_cm(src.read(1))


def test_static_flood_is_the_coast_connected_land_below_the_static_level_and_nests_in_every_event(tmp_path) -> None:
    root = tmp_path
    _setup(root)
    _write_boundaries(root / "inputs" / "1" / "inputs", [(10.0002, 49.9985)], {SCN: [2.5], "RP100_SLR_1000": [3.5]})
    _write_boundaries(root / "inputs" / "5" / "inputs", [(10.0002, 49.9985 - M * D)], {SCN: [3.5], "RP100_SLR_1000": [4.5]})
    static_inputs = _static_inputs(root, slr_m=2.2)  # reaches tile 1's side with tile 3
    flooding = {**FLOODING, "slr_propagation": "two_component"}
    kw = dict(flooding_config=flooding, static_level_inputs=static_inputs)
    first = root / "mo" / "1" / "results" / "solve" / "static_waterdepth_SLR_1000.tif"
    out = root / "mo" / "1" / "results" / "static_waterdepth_SLR_1000.tif"
    first.parent.mkdir(parents=True, exist_ok=True)
    first5 = root / "mo" / "5" / "results" / "solve" / "static_waterdepth_SLR_1000.tif"
    first5.parent.mkdir(parents=True, exist_ok=True)
    with TileScenarioRunner("5", **_runner_kwargs(root, 5, **kw)) as runner:
        runner.solve(STATIC_EVENT, "SLR_1000", str(first5), "RP100")
    with TileScenarioRunner("1", **_runner_kwargs(root, 1, **kw)) as runner:
        res = runner.solve(STATIC_EVENT, "SLR_1000", str(first), "RP100")
        runner.update(STATIC_EVENT, "SLR_1000", str(first), str(out), "RP100")
        event = _output(root, 1, "RP100_SLR_1000", first_solve=True)
        runner.solve("RP100", "SLR_1000", str(event))
    with rasterio.open(root / "inputs" / "1" / "inputs" / "dem.tif") as src:
        dem = decode_dem_cm(src.read(1))
    static, flood = _read(out), _read(event)
    land = np.zeros((M, N), bool)
    land[:, 3:] = True
    expected = land & (dem < 2.2)  # static level: MSL 0 + offset 0 + fingerprint 2.2 m
    assert res["outcome"] == "solved" and res["diagnostics"]["n_static_wet_cells"] == int(expected.sum()) > 0
    assert np.allclose(static[expected], 2.2 - dem[expected], atol=0.01) and (static[~expected] == 0).all()
    assert (flood[expected] >= static[expected] - 0.01).all()  # every event holds the static flood

    hop1 = root / "mo" / "3" / "results" / "solve" / "static_waterdepth_SLR_1000.tif"
    hop1.parent.mkdir(parents=True, exist_ok=True)
    with TileScenarioRunner("3", **_runner_kwargs(root, 3, **kw)) as runner:
        assert runner.solve(STATIC_EVENT, "SLR_1000", str(hop1), "RP100")["outcome"] == "solved"
    assert (_read(hop1)[:, 0] > 0).all()  # seeded from tile 1's static flood across their side


def test_static_flood_of_a_hop1_tile_needs_its_partners_static_output(tmp_path) -> None:
    _setup(tmp_path)
    kw = dict(flooding_config={**FLOODING, "slr_propagation": "two_component"},
              static_level_inputs=_static_inputs(tmp_path, slr_m=1.5))
    out = tmp_path / "mo" / "3" / "results" / "solve" / "static_waterdepth_SLR_1000.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TileScenarioRunner("3", **_runner_kwargs(tmp_path, 3, **kw)) as runner:
        with pytest.raises(FileNotFoundError, match="static_SLR_1000"):
            runner.solve(STATIC_EVENT, "SLR_1000", str(out), "RP100")
    assert not out.exists()
