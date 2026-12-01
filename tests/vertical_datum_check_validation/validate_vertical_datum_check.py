"""input_analysis/vertical_datum_check.py: helpers on synthetic input."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "input_analysis"))
import vertical_datum_check as vdc  # noqa: E402


def test_bilinear_wraps_across_the_date_line() -> None:
    lon = -180 + 0.5 + np.arange(360)
    grid = np.tile(np.cos(np.radians(lon)), (180, 1))
    value = vdc.bilinear(grid, 89.5, -1.0, -179.5, 1.0, [10.0, -20.3], [179.9, 0.25])
    assert np.allclose(value, [-1.0, 1.0], atol=1e-3)


def test_robust_sd_ignores_outliers() -> None:
    x = np.random.default_rng(0).normal(0.0, 0.2, 5000)
    assert vdc.mad_sd(np.append(x, [50.0] * 100)) == pytest.approx(0.2, rel=0.1)


def test_sites_cover_every_inhabited_continent_and_south_east_asia() -> None:
    lon, lat = np.array([s[1] for s in vdc.SITES]), np.array([s[2] for s in vdc.SITES])
    regions = pd.Series(vdc.region_of(lat, lon)).value_counts()
    assert regions["SE Asia"] + regions["Philippines"] >= 12
    for name in ("S Asia", "E Asia/Japan", "W Africa", "E Africa/Arabia", "S America", "Caribbean/C America",
                 "US Atlantic+Gulf", "Europe N/W", "Australia/NZ"):
        assert regions[name] >= 2, name
    assert len({s[0] for s in vdc.SITES}) == len(vdc.SITES)


def test_bootstrap_shows_a_gain_only_where_there_is_one() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    truth = rng.normal(0.0, 0.1, n)
    d = pd.DataFrame({"lat": rng.uniform(-10, 10, n), "lon": rng.uniform(100, 120, n), "region": ["a"] * 1000 + ["b"] * 1000})
    d[vdc.OPTIONS[0]] = truth + np.where(d.region == "a", rng.normal(0, 0.3, n), 0.0)
    d[vdc.USED] = truth
    t = vdc.bootstrap_gain(d).set_index("region")
    assert t.loc["a", "change_hi"] < -0.1
    assert t.loc["b", "change_lo"] <= 0.0 <= t.loc["b", "change_hi"]


def test_run_names_the_missing_inputs(tmp_path) -> None:
    class Empty:
        work = tmp_path

    with pytest.raises(SystemExit, match="icesat2_ground.csv"):
        vdc.run(Empty(), tmp_path / "figures")


def test_a_geoid_cut_short_scatters_more_and_restoring_the_rest_helps() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    noise = {degree: rng.normal(0.0, 0.5 * 150 / degree, n) for degree in vdc.TRUNCATIONS}

    class Fake:
        def truncated_geoid(self, key, degree, lat, lon):
            missing = 0.0 if degree == vdc.XGM_MAX_DEGREE else noise[degree]
            return 30.0 + missing + (0.2 * noise[150] if key == "goco06s" else 0.0)

    d = pd.DataFrame({"lat": rng.uniform(-10, 10, n), "lon": rng.uniform(100, 120, n), vdc.USED: rng.normal(0, 0.05, n),
                      vdc.OPTIONS[0]: rng.normal(0, 0.06, n)})
    t = vdc.truncation_table(vdc.truncated_errors(Fake(), d), d, "altimetry").set_index(["series", "degree"])
    sd = t.sd_m
    assert sd["xgm", vdc.XGM_MAX_DEGREE] < sd["xgm", 719] < sd["xgm", 300] < sd["xgm", 150]
    assert sd["goco_xgm", 300] < sd["goco", 300]
    assert ((t.sd_lo <= t.sd_m) & (t.sd_m <= t.sd_hi)).all()


def test_published_formula_keeps_the_conversion_shift_and_the_geoid_error() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    geoid_error = rng.normal(0.0, 0.4, n)

    class Fake:
        def shift(self, lat):
            return np.full(len(lat), -0.3)

        def offset(self, option, lat, lon):
            return np.zeros(len(lat))

    d = pd.DataFrame({"lat": rng.uniform(-10, 20, n), "lon": rng.uniform(95, 140, n), "truth": rng.normal(1.0, 0.1, n)})
    d["mdt"] = d.truth + 0.3
    d[vdc.USED] = 0.0
    errors = pd.DataFrame({("goco", vdc.GOCO_MAX_DEGREE): geoid_error})
    regions, table = vdc.published_comparison(Fake(), d, errors)
    table = table.set_index("sea level")
    assert table.loc["their formula", "error_mean_m"] == pytest.approx(0.3, abs=0.03)
    assert table.loc["with conversion", "error_mean_m"] == pytest.approx(0.0, abs=0.03)
    assert table.loc["their formula", "error_sd_m"] == pytest.approx(0.4, rel=0.1)
    assert table.loc["XGM2019e, as used", "error_sd_m"] == pytest.approx(0.0, abs=1e-9)
    assert regions.set_index("region").loc["Southeast Asia", "n"] == n


def _raster(path: Path) -> Path:
    profile = {"driver": "GTiff", "width": 4, "height": 4, "count": 1, "dtype": "float32", "crs": "EPSG:4326",
               "transform": vdc.rasterio.Affine(1, 0, 0, 0, -1, 4)}
    with vdc.rasterio.open(path, "w", **profile) as dst:
        dst.write(np.ones((1, 4, 4), np.float32))
    return path


def test_a_warp_is_retried_when_its_vrt_source_is_away_and_returns(tmp_path, monkeypatch) -> None:
    source, away = _raster(tmp_path / "tile.tif"), tmp_path / "away.tif"
    vrt = tmp_path / "all.vrt"
    vrt.write_text(
        '<VRTDataset rasterXSize="4" rasterYSize="4"><SRS>EPSG:4326</SRS><GeoTransform>0,1,0,4,0,-1</GeoTransform>'
        '<VRTRasterBand dataType="Float32" band="1"><SimpleSource><SourceFilename relativeToVRT="1">tile.tif</SourceFilename>'
        '<SourceBand>1</SourceBand><SourceProperties RasterXSize="4" RasterYSize="4" DataType="Float32" BlockXSize="4" BlockYSize="4"/>'
        '<SrcRect xOff="0" yOff="0" xSize="4" ySize="4"/><DstRect xOff="0" yOff="0" xSize="4" ySize="4"/>'
        '</SimpleSource></VRTRasterBand></VRTDataset>')
    source.rename(away)
    waits = []

    def comes_back(seconds):
        waits.append(seconds)
        away.rename(source)

    monkeypatch.setattr("config_utils.time.sleep", comes_back)
    out = vdc._from_share(vdc._warp, vrt, (4, 4), np.float32, np.nan, dst_transform=vdc.rasterio.Affine(1, 0, 0, 0, -1, 4),
                          dst_crs="EPSG:4326", dst_nodata=np.nan)
    assert len(waits) == 1
    assert (out == 1).all()


def test_only_input_errors_are_retried(monkeypatch) -> None:
    monkeypatch.setattr("config_utils.time.sleep", lambda seconds: None)
    for error, kind, tries in ((RuntimeError("NetCDF: HDF error"), OSError, 4), (RuntimeError("other"), RuntimeError, 1),
                               (vdc.WarpOperationError("bad grid"), vdc.WarpOperationError, 1)):
        calls = []

        def read():
            calls.append(1)
            raise error

        with pytest.raises(kind):
            vdc._from_share(read)
        assert len(calls) == tries


def test_a_share_that_is_away_raises_instead_of_dropping_the_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("config_utils.time.sleep", lambda seconds: None)
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "dem.tif").touch()
    assert vdc._listed(tmp_path, "7/dem.tif")
    assert not vdc._listed(tmp_path, "8/dem.tif")
    with pytest.raises(OSError):
        vdc._listed(tmp_path / "away", "7/dem.tif")
