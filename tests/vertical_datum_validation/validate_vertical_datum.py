"""Cover vertical_datum's datum-bridge registry and nodata/sign handling on synthetic grids.

No <data_root> dependency: compute_single_geoid_grid and the real
OSGM15/GOCO06s sign convention are instead confirmed empirically against PROJ's
own registered ETRS89->ODN transform (see TODO.md, Section 3 verification notes).
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vertical_datum import (  # noqa: E402
    compute_vertical_datum_offset,
    compute_vertical_datum_offset_at_points,
    sample_geoid_offset,
    sample_geoid_offset_at_points,
)


def _write_raster(path: Path, values: np.ndarray, transform: Affine, nodata: float | None) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", dtype="float32", count=1,
        height=values.shape[0], width=values.shape[1],
        crs="EPSG:4326", transform=transform, nodata=nodata,
    ) as dst:
        dst.write(values.astype(np.float32), 1)


def test_unknown_native_datum_raises_not_implemented() -> None:
    print("=== compute_vertical_datum_offset: unknown native_datum raises, never falls through ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        egm_path = tmpdir / "egm_goco_diff.tif"
        _write_raster(egm_path, np.full((100, 100), 2.5), transform, None)
        with pytest.raises(NotImplementedError):
            compute_vertical_datum_offset(
                "bogus_datum", transform, "EPSG:4326", 100, 100, geoid_offset_raster=egm_path,
            )
        print("PASS: a bogus datum raises NotImplementedError")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_odn_osgm15_combines_hybrid_and_goco_grids_correctly() -> None:
    print("=== compute_vertical_datum_offset: odn_osgm15 = N_hybrid - N_goco, fully covered grid ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        hybrid_path = tmpdir / "hybrid.tif"
        goco_path = tmpdir / "goco_abs.tif"
        egm_path = tmpdir / "egm_goco_diff.tif"  # unused by this branch, must still be accepted
        _write_raster(hybrid_path, np.full((50, 50), 45.5), transform, None)
        _write_raster(goco_path, np.full((50, 50), 46.6), transform, None)
        _write_raster(egm_path, np.full((50, 50), 0.0), transform, None)

        offset = compute_vertical_datum_offset(
            "odn_osgm15", transform, "EPSG:4326", 50, 50,
            geoid_offset_raster=egm_path, hybrid_grid_raster=hybrid_path, goco06s_absolute_raster=goco_path,
        )
        np.testing.assert_allclose(offset, -1.1, atol=1e-4)
        print(f"PASS: offset = {offset[0, 0]:.4f} (expected 45.5 - 46.6 = -1.1)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_navd88_geoid18_combines_hybrid_and_goco_grids_correctly() -> None:
    print("=== compute_vertical_datum_offset: navd88_geoid18 = N_hybrid - N_goco, same formula as odn_osgm15 ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        hybrid_path = tmpdir / "hybrid.tif"  # stands in for the cached NAD83(2011)->ITRF2014 shift raster
        goco_path = tmpdir / "goco_abs.tif"
        egm_path = tmpdir / "egm_goco_diff.tif"  # unused by this branch, must still be accepted
        _write_raster(hybrid_path, np.full((50, 50), -32.9), transform, None)
        _write_raster(goco_path, np.full((50, 50), -33.5), transform, None)
        _write_raster(egm_path, np.full((50, 50), 0.0), transform, None)

        offset = compute_vertical_datum_offset(
            "navd88_geoid18", transform, "EPSG:4326", 50, 50,
            geoid_offset_raster=egm_path, hybrid_grid_raster=hybrid_path, goco06s_absolute_raster=goco_path,
        )
        np.testing.assert_allclose(offset, 0.6, atol=1e-4)
        print(f"PASS: offset = {offset[0, 0]:.4f} (expected -32.9 - (-33.5) = 0.6)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_odn_osgm15_nodata_near_boundary_is_filled_not_blended() -> None:
    print("=== compute_vertical_datum_offset: a small nodata gap is nearest-filled, not blended ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        hybrid = np.full((50, 50), 45.5, dtype=np.float32)
        hybrid[:, 40:] = -32768.0  # "offshore", no OSGM15 coverage
        hybrid_path = tmpdir / "hybrid.tif"
        goco_path = tmpdir / "goco_abs.tif"
        egm_path = tmpdir / "egm_goco_diff.tif"
        _write_raster(hybrid_path, hybrid, transform, -32768.0)
        _write_raster(goco_path, np.full((50, 50), 46.6), transform, None)
        _write_raster(egm_path, np.full((50, 50), 0.0), transform, None)

        offset = compute_vertical_datum_offset(
            "odn_osgm15", transform, "EPSG:4326", 50, 50,
            geoid_offset_raster=egm_path, hybrid_grid_raster=hybrid_path, goco06s_absolute_raster=goco_path,
        )
        assert not np.isnan(offset).any(), "nodata leaked into the result instead of being filled"
        # Filled cells take the nearest valid value (45.5 - 46.6 = -1.1), not a blend
        # with the raw -32768 sentinel (which would be a wildly different number).
        np.testing.assert_allclose(offset, -1.1, atol=1e-3)
        print("PASS: the nodata region is nearest-filled to -1.1, not contaminated by the raw sentinel")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_odn_osgm15_gap_too_large_to_fill_raises() -> None:
    print("=== compute_vertical_datum_offset: a gap beyond fillnodata's reach raises, not NaN ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        hybrid = np.full((400, 400), -32768.0, dtype=np.float32)
        hybrid[0, 0] = 45.5  # one valid pixel, everything else is "offshore"
        hybrid_path = tmpdir / "hybrid.tif"
        goco_path = tmpdir / "goco_abs.tif"
        egm_path = tmpdir / "egm_goco_diff.tif"
        _write_raster(hybrid_path, hybrid, transform, -32768.0)
        _write_raster(goco_path, np.full((400, 400), 46.6), transform, None)
        _write_raster(egm_path, np.full((400, 400), 0.0), transform, None)

        with pytest.raises(ValueError, match="no valid coverage"):
            compute_vertical_datum_offset(
                "odn_osgm15", transform, "EPSG:4326", 400, 400,
                geoid_offset_raster=egm_path, hybrid_grid_raster=hybrid_path, goco06s_absolute_raster=goco_path,
            )
        print("PASS: a gap too large for fillnodata raises ValueError instead of injecting NaN")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_point_sampling_matches_raster_sampling() -> None:
    print("=== sample_geoid_offset_at_points agrees with sample_geoid_offset at the same points ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, -1.0, 0, -0.01, 1.0)
        values = np.linspace(40.0, 50.0, 100 * 100).reshape(100, 100).astype(np.float32)
        raster_path = tmpdir / "grid.tif"
        _write_raster(raster_path, values, transform, None)

        lons = np.array([-0.5, 0.0, 0.3])
        lats = np.array([0.5, 0.0, -0.2])
        point_result = sample_geoid_offset_at_points(raster_path, lons, lats)

        # Independent cross-check: reproject onto a 1-pixel destination grid centred
        # exactly on each point - GDAL's own bilinear, not sample_geoid_offset_at_points'
        # map_coordinates-based one - and compare.
        for lon, lat, expected_point_value in zip(lons, lats, point_result):
            tiny_transform = Affine(1e-7, 0, lon - 5e-8, 0, -1e-7, lat + 5e-8)
            reprojected = sample_geoid_offset(raster_path, tiny_transform, "EPSG:4326", 1, 1)
            np.testing.assert_allclose(expected_point_value, reprojected[0, 0], atol=1e-3)
        print("PASS: point sampling matches an independent GDAL-reproject point sample")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_points_outside_hybrid_coverage_raises() -> None:
    print("=== compute_vertical_datum_offset_at_points: an out-of-coverage point raises ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="vertical_datum_test_"))
    try:
        transform = Affine(0.01, 0, 0.0, 0, -0.01, 1.0)
        hybrid_path = tmpdir / "hybrid.tif"
        goco_path = tmpdir / "goco_abs.tif"
        egm_path = tmpdir / "egm_goco_diff.tif"
        _write_raster(hybrid_path, np.full((50, 50), 45.5), transform, None)
        _write_raster(goco_path, np.full((50, 50), 46.6), transform, None)
        _write_raster(egm_path, np.full((50, 50), 0.0), transform, None)

        with pytest.raises(ValueError, match="no coverage"):
            compute_vertical_datum_offset_at_points(
                "odn_osgm15", np.array([100.0]), np.array([100.0]),
                geoid_offset_raster=egm_path, hybrid_grid_raster=hybrid_path, goco06s_absolute_raster=goco_path,
            )
        print("PASS: a station outside the hybrid grid's coverage raises instead of silently continuing")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_mdt_shift_matches_the_published_constants() -> None:
    from mdt_conventions import ellipsoid_potential, mdt_convention_shift

    assert abs(ellipsoid_potential(6378137.0, 298.257223563) - 62_636_851.71) < 0.05  # WGS84's published U0
    topex = ellipsoid_potential(6378136.3, 298.257)
    assert abs(topex - 62_636_858.57) < 0.02
    lat = np.array([0.0, 35.2644, 90.0])
    shift = mdt_convention_shift(lat, reference_potential_m2_s2=topex, target_tide_system="zero_tide")
    assert np.allclose(shift, [-0.195, -0.294, -0.4925], atol=0.002)  # no tide term at sin^2 = 1/3
    free = mdt_convention_shift(lat, reference_potential_m2_s2=topex)
    # Ekman (1989): mean minus tide free = 1.3 (9.9 - 29.6 sin^2) cm
    assert np.allclose(free - shift[1], 0.013 * (9.9 - 29.6 * np.sin(np.radians(lat)) ** 2), atol=0.004)
    same = mdt_convention_shift(lat, reference_potential_m2_s2=62_636_855.69, tide_system="tide_free")
    assert np.allclose(same, 0.0)
    with pytest.raises(ValueError, match="tide system"):
        mdt_convention_shift(lat, reference_potential_m2_s2=topex, tide_system="mean")


def test_mdt_without_a_stated_ellipsoid_is_refused(tmp_path) -> None:
    import xarray as xr
    from mdt_conventions import mdt_reference_potential

    with pytest.raises(KeyError, match="reference ellipsoid"):
        mdt_reference_potential(xr.Dataset({"mdt": ("x", [0.1])}), "mdt.nc")


def _gfc(path: Path, tide_system: str, terms: dict[tuple[int, int], tuple[float, float]]) -> Path:
    rows = [f"gfc {n} {m} {c:.16e} {s:.16e} 0.0 0.0" for (n, m), (c, s) in sorted({(0, 0): (1.0, 0.0), **terms}.items())]
    path.write_text("\n".join([
        "product_type gravity_field", "modelname test", "earth_gravity_constant 3.986004415e14", "radius 6378136.3",
        "max_degree 4", "errors no", "norm fully_normalized", f"tide_system {tide_system}", "end_of_head", *rows]) + "\n")
    return path


def test_geoid_offset_is_the_shape_difference_on_the_ellipsoid(tmp_path) -> None:
    pytest.importorskip("pyshtools")
    from vertical_datum import C20_TIDE_FREE_MINUS_ZERO, compute_geoid_offset_grid

    every = {(n, m): (0.0, 0.0) for n in range(1, 5) for m in range(n + 1)}
    egm = _gfc(tmp_path / "egm.gfc", "tide_free", {**every, (2, 0): (1e-7 + C20_TIDE_FREE_MINUS_ZERO, 0.0),
                                                   (3, 2): (2e-8, -3e-8)})
    target = _gfc(tmp_path / "t.gfc", "zero_tide", {**every, (2, 0): (1e-7, 0.0)})
    offset, transform, crs = compute_geoid_offset_grid(target, egm, step_deg=5.0)
    assert offset.shape == (36, 72) and crs == "EPSG:4326"
    # degree 2 differs by the tide system only and cancels; degree 3, order 2 is left:
    # N = (GM / (r g)) (a / r)^3 P32(sin phi') (C cos 2 lon + S sin 2 lon), phi' geocentric
    lon = np.radians(transform.c + transform.a * (np.arange(72) + 0.5))
    lat = np.radians(transform.f + transform.e * (np.arange(36) + 0.5))
    e2 = (2 - 1 / 298.257223563) / 298.257223563
    nu = 6378137.0 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    x, z = nu * np.cos(lat), nu * (1 - e2) * np.sin(lat)
    r, t = np.hypot(x, z), z / np.hypot(x, z)
    p32 = np.sqrt(2 * 7 * 1 / 120) * 15 * t * (1 - t**2)
    g = 9.7803253359 * (1 + 0.00193185265241 * np.sin(lat) ** 2) / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    expected = (3.986004415e14 / (r * g) * (6378136.3 / r) ** 3 * p32)[:, None] * (2e-8 * np.cos(2 * lon) - 3e-8 * np.sin(2 * lon))
    assert np.abs(expected).max() > 0.1
    assert np.allclose(offset, expected, atol=1e-5)
    with pytest.raises(ValueError, match="cannot hold degree"):
        compute_geoid_offset_grid(target, egm, step_deg=60.0)


def test_unknown_tide_system_is_refused(tmp_path) -> None:
    pytest.importorskip("pyshtools")
    from vertical_datum import compute_geoid_offset_grid

    good = _gfc(tmp_path / "a.gfc", "tide_free", {(2, 0): (1e-7, 0.0)})
    with pytest.raises(ValueError, match="tide system"):
        compute_geoid_offset_grid(_gfc(tmp_path / "b.gfc", "mean_tide", {(2, 0): (1e-7, 0.0)}), good, step_deg=10.0)


def main() -> None:
    test_unknown_native_datum_raises_not_implemented()
    test_odn_osgm15_combines_hybrid_and_goco_grids_correctly()
    test_navd88_geoid18_combines_hybrid_and_goco_grids_correctly()
    test_odn_osgm15_nodata_near_boundary_is_filled_not_blended()
    test_odn_osgm15_gap_too_large_to_fill_raises()
    test_point_sampling_matches_raster_sampling()
    test_points_outside_hybrid_coverage_raises()
    print("All vertical_datum.py validation checks passed.")


if __name__ == "__main__":
    main()
