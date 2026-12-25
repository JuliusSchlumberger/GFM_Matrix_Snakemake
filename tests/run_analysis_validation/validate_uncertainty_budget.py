"""Check the EAI range per uncertainty source on a synthetic land-motion matrix."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))
import geopandas as gpd  # noqa: E402
from compute_uncertainty_budget import (  # noqa: E402
    GLOBAL, METHOD_SOURCE, SLR_SOURCE, MethodRatios, method_ratios, plot_budget, tile_country_shares,
    tile_exposed_population, tile_run_keys, uncertainty_budget,
)
from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN  # noqa: E402
from shapely.geometry import box  # noqa: E402

LEVELS_MM = [-1000.0, 0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0]
YEARS = [2050, 2100]
METHOD = MethodRatios(pd.DataFrame({"low": [0.8, 0.9], "high": [1.1, 0.95], "n_tiles": [3, 1]},
                                   index=pd.Index(["AAA", "BBB"], name="ISO")), 0.9, 1.05, 4)


DESIGN_OFFSETS_MM = [-1000.0, 0.0, 500.0, 1000.0]


def _budget(curvature: float = 0.0, defences_move: bool = False) -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [("AAA", -2.0, 1.0), ("AAA", 3.0, 2.0), ("BBB", 0.0, 0.5), ("CCC", 1.0, 3.0)],
        names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN])
    # EAI linear in the level inside the modelled range: a level shift moves it by the same amount in every year.
    slope = np.array([[2.0], [1.0], [5.0], [3.0]])
    levels = np.array(LEVELS_MM)

    def curve(offset_mm: float) -> pd.DataFrame:
        x = levels - offset_mm
        if defences_move:  # defences hold to the design level, so a ground error leaves the EAI unchanged
            return pd.DataFrame(1e4 + slope * np.maximum(x, 0.0), index=index)
        return pd.DataFrame(1e4 + slope * levels + curvature * (levels + 1000.0) ** 2, index=index)

    by_class = curve(0.0)
    designs = {o: curve(o) for o in DESIGN_OFFSETS_MM}
    traj = pd.DataFrame({"SSP2_p17": [0.0, 100.0, 300.0], "SSP2_p50": [0.0, 150.0, 550.0],
                         "SSP2_p83": [0.0, 200.0, 800.0]}, index=pd.Index([2020, 2050, 2100], name="year"))
    no_growth = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["ssp", "ISO"]))
    return uncertainty_budget(by_class, LEVELS_MM, no_growth, traj, ["SSP2"], YEARS, {"a": 0.3, "b": 0.2}, METHOD,
                              {"n": 0.2}, designs)


def test_every_level_range_brackets_the_median() -> None:
    table = _budget()
    table = table[table["source"].isin([SLR_SOURCE, "dem_bias_a", "dem_bias_b"])]
    assert (table["eai_low"] <= table["eai_p50"] + 1e-9).all()
    assert (table["eai_high"] >= table["eai_p50"] - 1e-9).all()
    assert table.groupby(["scope", "year"])["eai_p50"].nunique().eq(1).all()


def test_dem_bias_adds_in_quadrature_over_countries_and_slr_range_linearly() -> None:
    table = _budget()
    for source, combine in [("dem_bias_a", lambda d: np.sqrt((d ** 2).sum())), (SLR_SOURCE, np.sum)]:
        rows = table[(table["source"] == source) & (table["year"] == 2100)]
        countries, world = rows[rows["scope"] != GLOBAL], rows[rows["scope"] == GLOBAL].iloc[0]
        assert world["eai_high"] - world["eai_p50"] == pytest.approx(
            combine(countries["eai_high"] - countries["eai_p50"]))
        assert world["eai_p50"] == pytest.approx(countries["eai_p50"].sum())


def test_dem_bias_range_is_time_invariant_and_scales_with_sigma() -> None:
    table = _budget().set_index(["scope", "source", "year"])
    width = (table["eai_high"] - table["eai_low"]).loc[GLOBAL]
    assert width[("dem_bias_a", 2050)] == pytest.approx(width[("dem_bias_a", 2100)])
    assert width[("dem_bias_a", 2100)] == pytest.approx(1.5 * width[("dem_bias_b", 2100)])
    assert width[(SLR_SOURCE, 2100)] > width[(SLR_SOURCE, 2050)]


def test_method_range_scales_the_median_by_the_ratio_bounds() -> None:
    table = _budget()
    rows = table[(table["source"] == METHOD_SOURCE) & (table["year"] == 2100)].set_index("scope")
    assert rows.at["AAA", "eai_low"] == pytest.approx(0.8 * rows.at["AAA", "eai_p50"])
    assert rows.at["BBB", "eai_high"] == pytest.approx(0.95 * rows.at["BBB", "eai_p50"])
    assert np.isnan(rows.at["CCC", "eai_low"])
    assert rows.at[GLOBAL, "eai_high"] == pytest.approx(1.05 * rows.at[GLOBAL, "eai_p50"])


def test_each_tile_is_scored_at_its_own_parameter() -> None:
    per_tile = pd.DataFrame({"tile_id": [1, 1, 2, 2], "run_key": ["eikonal_landcover_fsf0.1", "eikonal_landcover_fsf0.5"] * 2,
                             "matched_pop": [10.0, 20.0, 30.0, 40.0], "model_only_pop": [1.0, 2.0, 3.0, 4.0],
                             "sfincs_only_pop": [5.0, 6.0, 7.0, 8.0]})
    flooding = {"model": "eikonal", "friction_source": "landcover", "volume_cap": {"enabled": False},
                "friction_scale_factor": 0.1}
    keys = tile_run_keys(flooding, [1, 2])
    assert keys.tolist() == ["eikonal_landcover_fsf0.1"] * 2
    pop = tile_exposed_population(per_tile, keys)
    assert pop.loc[2].tolist() == [33.0, 37.0]


def test_tile_shares_split_a_border_tile_by_land_area() -> None:
    tiles = gpd.GeoDataFrame({"tile_id": [0, 1]}, geometry=[box(0, 0, 2, 1), box(2, 0, 3, 1)], crs="EPSG:4326")
    units = gpd.GeoDataFrame({"ISO": ["AAA", "BBB"]}, geometry=[box(0, 0, 1, 1), box(1, 0, 3, 1)], crs="EPSG:4326")
    shares = tile_country_shares(tiles, units)
    assert shares.loc[0].tolist() == pytest.approx([0.5, 0.5])
    assert shares.loc[1].tolist() == pytest.approx([0.0, 1.0])


def test_bootstrap_ratio_brackets_the_pooled_ratio_and_is_seeded() -> None:
    rng = np.random.default_rng(1)
    pop = pd.DataFrame({"pop_model": rng.uniform(50, 150, 60)}, index=pd.Index(range(60), name="tile_id"))
    pop["pop_sfincs"] = pop["pop_model"] * rng.uniform(0.7, 1.1, 60)
    shares = pd.DataFrame({"AAA": [1.0] * 30 + [0.0] * 30, "BBB": [0.0] * 30 + [1.0] * 30}, index=pop.index)
    ratios = method_ratios(pop, shares, 300, 0)
    pooled = pop["pop_sfincs"].sum() / pop["pop_model"].sum()
    assert ratios.global_low < pooled < ratios.global_high
    assert ratios.country["n_tiles"].tolist() == [30, 30]
    assert (ratios.country["high"] - ratios.country["low"]).min() > ratios.global_high - ratios.global_low
    again = method_ratios(pop, shares, 300, 0)
    assert again.global_low == ratios.global_low and again.country.equals(ratios.country)


def test_dem_noise_leaves_a_linear_curve_and_raises_a_convex_one() -> None:
    def noise(curvature: float) -> pd.DataFrame:
        table = _budget(curvature)
        return table[(table["source"] == "dem_noise_n") & (table["scope"] == GLOBAL)]

    linear = noise(0.0)
    assert linear["eai_low"].to_numpy() == pytest.approx(linear["eai_high"].to_numpy())
    convex = noise(1e-3)
    assert ((convex["eai_high"] - convex["eai_p50"]) > 0).all()
    assert (convex["eai_low"] == convex["eai_p50"]).all()


def test_a_ground_error_moves_the_defences_with_the_sea() -> None:
    table = _budget(defences_move=True)
    dem = table[table["source"].str.startswith("dem_")]
    assert dem["eai_low"].to_numpy() == pytest.approx(dem["eai_p50"].to_numpy())
    assert dem["eai_high"].to_numpy() == pytest.approx(dem["eai_p50"].to_numpy())


def test_budget_figure_is_written_with_its_caption(tmp_path: Path) -> None:
    path = tmp_path / "uncertainty_budget.png"
    plot_budget(_budget(), path, {"SSP2": "SSP2-4.5"}, "Not shown: none.")
    assert path.exists() and path.with_suffix(".pdf").exists()
    caption = path.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    assert caption[0].startswith("By 2100 (SSP2-4.5)") and caption[-1] == "Not shown: none."
