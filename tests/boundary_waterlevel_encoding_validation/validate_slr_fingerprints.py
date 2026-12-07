"""Synthetic checks of the SLR fingerprints: AR6 total minus vertical land motion, levels below 0."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "preparation"))

import boundaries as bnd  # noqa: E402
import prepare_boundary_conditions as pbc  # noqa: E402
from config_utils import merged_waterlevel_names  # noqa: E402

FILE_T = "wl_{return_period}_{waterlevel_name}.nc"
VAR_T = "wl_{return_period}_{waterlevel_name}"
# gauge 7, three ocean grid points (two on the equator, one at 60 N) and one land grid point
LOCATIONS = np.array([7, 1_000_000_000, 1_000_000_001, 1_000_000_002, 1_000_000_003])
LON = np.array([0.3, 0.0, 10.0, 20.0, 30.0])
LAT = np.array([0.0, 0.0, 0.0, 60.0, 0.0])
TOTAL_MM = np.array([900.0, 600.0, 500.0, 400.0, np.nan])
VLM_MM = np.array([400.0, 100.0, 0.0, -200.0, 50.0])  # + = sinking
CLIMATE_MEAN_M = (0.5 + 0.5 + 0.6 * np.cos(np.radians(60))) / (2 + np.cos(np.radians(60)))


def _write_ar6(slr_dir: Path, component: str, median_2100_mm: np.ndarray, locations: np.ndarray = LOCATIONS) -> None:
    n = len(locations)
    values = np.zeros((3, 2, n))
    values[:, 1, :] = [2 * median_2100_mm[:n], median_2100_mm[:n], 3 * median_2100_mm[:n]]  # only the 2100 median is read
    ds = xr.Dataset({"sea_level_change": (("quantiles", "years", "locations"), values),
                     "lat": ("locations", LAT[:n]), "lon": ("locations", LON[:n])},
                    coords={"quantiles": [0.17, 0.5, 0.83], "years": [2020, 2100], "locations": locations})
    (slr_dir / "ssp245").mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(slr_dir / "ssp245" / f"{component}_ssp245_medium_confidence_values.nc")


def _stations() -> xr.Dataset:
    # nearest AR6 points: the gauge, the grid point at 10 E, none (global-mean fallback)
    return xr.Dataset(coords={"station_x_coordinate": ("stations", [0.2, 10.1, 50.0]),
                              "station_y_coordinate": ("stations", [0.1, 0.0, 50.0])})


def _fingerprints(tmp_path: Path, targets: list[float]) -> xr.Dataset:
    return pbc.compute_slr_fingerprints(_stations(), tmp_path, "ssp245", "medium", targets, 0.049,
                                        tmp_path / "base.nc", tmp_path / "fp.nc")


def test_fingerprint_scales_total_minus_land_motion_by_its_area_mean(tmp_path: Path) -> None:
    _write_ar6(tmp_path, "total", TOTAL_MM)
    _write_ar6(tmp_path, "verticallandmotion", VLM_MM)
    fp = _fingerprints(tmp_path, [-1.0, 0.0, 1.0])
    base_m = np.array([0.5, 0.5, CLIMATE_MEAN_M])
    assert fp.attrs["global_mean_2100_m"] == pytest.approx(CLIMATE_MEAN_M)
    np.testing.assert_allclose(fp["SLR_1000mm"].values, base_m / CLIMATE_MEAN_M)
    np.testing.assert_allclose(fp["SLR_-1000mm"].values, -base_m / CLIMATE_MEAN_M)
    np.testing.assert_allclose(fp["SLR_0mm"].values, 0.0)
    np.testing.assert_allclose(fp["SLR_baseline_offset"].values, 0.049 * base_m / CLIMATE_MEAN_M)


def test_fingerprint_cache_from_another_ar6_component_is_rebuilt(tmp_path: Path) -> None:
    _write_ar6(tmp_path, "total", TOTAL_MM)
    _write_ar6(tmp_path, "verticallandmotion", VLM_MM)
    fresh = _fingerprints(tmp_path, [1.0]).load()
    stale = fresh.copy()
    stale["SLR_1000mm"] = stale["SLR_1000mm"] + 1.0
    stale.attrs = {k: v for k, v in fresh.attrs.items() if k != "slr_component"}
    stale.to_netcdf(tmp_path / "fp.nc")
    np.testing.assert_allclose(_fingerprints(tmp_path, [1.0])["SLR_1000mm"].values, fresh["SLR_1000mm"].values)
    current = fresh.copy()
    current["SLR_1000mm"] = current["SLR_1000mm"] + 1.0
    (tmp_path / "fp.nc").unlink()
    current.to_netcdf(tmp_path / "fp.nc")
    np.testing.assert_allclose(_fingerprints(tmp_path, [1.0])["SLR_1000mm"].values, fresh["SLR_1000mm"].values + 1.0)


def test_ar6_files_with_different_locations_are_refused(tmp_path: Path) -> None:
    _write_ar6(tmp_path, "total", TOTAL_MM)
    _write_ar6(tmp_path, "verticallandmotion", VLM_MM, LOCATIONS[:-1])
    with pytest.raises(ValueError, match="different locations"):
        _fingerprints(tmp_path, [1.0])


def test_negative_level_lowers_total_and_static_level_below_slr_0(tmp_path: Path) -> None:
    assert merged_waterlevel_names({"waterlevel_names": ["SLR_0", "SLR_-1000", "SLR_2500"]},
                                   {"slr_intensities": ["SLR_500"]}) == ["SLR_-1000", "SLR_0", "SLR_500", "SLR_2500"]
    coords = {"station_x_coordinate": ("stations", [0.0, 1.0]), "station_y_coordinate": ("stations", [60.0, 60.0])}
    storm_tide, mdt, offset, fp = np.array([1.2, 0.8]), np.array([0.2, -0.1]), np.array([0.05, 0.04]), np.array([0.9, 1.1])
    coast_rp = xr.Dataset({"storm_tide_rp_0100": ("stations", storm_tide)}, coords=coords)
    slr = xr.Dataset({"SLR_-1000mm": ("stations", -fp), "SLR_0mm": ("stations", np.zeros(2))}, coords=coords)
    pbc.combine_scenarios(coast_rp, slr, tmp_path, [100], [-1.0, 0.0], FILE_T, VAR_T, mdt_arr=mdt, baseline_offset_arr=offset)
    with xr.open_dataset(tmp_path / "wl_RP100_SLR_-1000.nc") as ds:
        np.testing.assert_allclose(ds["wl_RP100_SLR_-1000"].values, storm_tide + mdt + offset - fp)
    mdt_path = tmp_path / "mdt.nc"
    xr.Dataset({"MDT": ("stations", mdt), "SLR_baseline_offset": ("stations", offset)}, coords=coords).to_netcdf(mdt_path)
    _, static = bnd.static_station_levels(tmp_path, FILE_T, VAR_T, mdt_path, "RP100", "SLR_-1000")
    np.testing.assert_allclose(static, mdt + offset - fp)


def test_a_resume_over_levels_from_another_fingerprint_is_refused(tmp_path: Path) -> None:
    pbc.check_slr_component(tmp_path, FILE_T)  # nothing there yet
    (tmp_path / "wl_RP100_SLR_500.nc").touch()
    with pytest.raises(RuntimeError, match="AR6 total \(no marker\) fingerprint"):
        pbc.check_slr_component(tmp_path, FILE_T)
    (tmp_path / pbc.SLR_COMPONENT_MARKER).write_text("total")
    with pytest.raises(RuntimeError, match="rerun without --skip-existing"):
        pbc.check_slr_component(tmp_path, FILE_T)
    (tmp_path / pbc.SLR_COMPONENT_MARKER).write_text(pbc.SLR_COMPONENT)
    pbc.check_slr_component(tmp_path, FILE_T)
