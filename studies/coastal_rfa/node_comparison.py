"""Answer how Dullaart et al., GFM-ST and Collings et al. agree on the coastline nodes, where and why they differ.

With --points stations, the same at the product's COAST-RP/GTSM stations instead (outputs suffixed
_stations): Dullaart et al. and GFM-ST there are the station's own levels.

Agreement at RP2, 10, 50, 100 and 1000; regions and drivers at RP100; in local mean sea level.
Only nodes a tile can use: inside some tile's station search box (bbox + station_search_buffer_deg,
at least station_search_min_size_deg, as boundaries.station_search_bounds), before the
ocean-connectivity filter. GFM-ST: the storm-tide product's
node levels (with wave setup); Dullaart et al.: the nearest product station's Dullaart et al. level (no setup);
Collings et al.: the published levels of the nearest RFA point within COAST_KM, datum converted as the
coastal_rfa source does (no smoothing, outlier removal or tail repair); with --rfa-levels, the built
coastal_rfa source's node levels instead.
Explanatory classes: GFM-ST's TC dominance at RP100 and wave exposure (setup blend weight, 0
sheltered to 1 exposed); for Collings et al. - GFM-ST also the nearest RFA point's setup flag and record
type and how the RFA level was found. Regions: Natural Earth
states and provinces (10m, cartopy), each node to the nearest.
Writes <study>/tables/node_*.csv and <study>/figures/fig04_node_agreement, fig06_rfa_production, fig09a-c maps
(node_attribution.py draws fig05).

Usage:
    python studies/coastal_rfa/node_comparison.py [--rfa-levels <coastal_rfa product_dir>/GFM_storm_tide_levels.nc]
        [--points nodes|stations] [--out-dir DIR]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import coastal_rfa as cr  # noqa: E402
from boundaries import station_search_bounds  # noqa: E402

log = logging.getLogger(__name__)
RP = 100
TABLE_RPS = (2, 10, 50, 100, 1000)  # in Collings et al., the storm-tide product and Dullaart et al.
COAST_KM = 5.0
AGREE_M = 0.25
AGREEMENT_BREAKS_M = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf]
AGREEMENT_LABELS = ("≤ 0.25 m", "0.25–0.5 m", "0.5–1 m", "1–2 m", "2–4 m", "> 4 m")
AGREEMENT_CMAP = "viridis_r"  # light (yellow) = close agreement
CLASS_RPS = (10, 100, 1000)
RP_STYLES = {10: ("#BCBDDC", "o"), 100: ("#807DBA", "s"), 1000: ("#3F007D", "^")}  # Purples, light = short RP
SCATTER_PAIR = "Collings et al. − GFM-ST"
MAP_BREAKS_M = [-4.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0]
MAP_CELL_DEG = 3.0  # as fig05
MAP_FIGURES = {
    "fig09a_production_minus_coast_rp": "GFM-ST − Dullaart et al.",
    "fig09b_rfa_minus_production": "Collings et al. − GFM-ST",
    "fig09c_rfa_minus_coast_rp": "Collings et al. − Dullaart et al.",
}
DATASET_NAMES = {"prod": "GFM-ST", "rfa": "Collings et al.", "coast_rp": "Dullaart et al."}
MIN_REGION_NODES = 200
MIN_REGION_STATIONS = 20
POINT_FILES = {"nodes": "node_levels.parquet", "stations": "levels.parquet"}
N_RANKED = 8
EXPOSURE_CLASSES = {"sheltered": (-np.inf, 0.1), "moderate": (0.1, 0.5), "exposed": (0.5, np.inf)}
EXPOSURE_LETTERS = {"sheltered": "S", "moderate": "M", "exposed": "E"}
SETUP_FLAGS = ("no", "yes")  # nearest RFA point's setup flag; nodes without one within COAST_KM left out
# One colour and marker per pair, in every panel (Okabe-Ito).
PAIRS = {
    "GFM-ST − Dullaart et al.": ("prod", "coast_rp", {"color": "#E69F00", "marker": "s"}),
    "Collings et al. − GFM-ST": ("rfa", "prod", {"color": "#0072B2", "marker": "o"}),
    "Collings et al. − Dullaart et al.": ("rfa", "coast_rp", {"color": "#009E73", "marker": "^"}),
}


def summarise(d: np.ndarray) -> dict:
    """Quantiles of `d` and the share within ±AGREE_M; NaN left out."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    q = np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": len(d), "p05_m": q[0], "p25_m": q[1], "median_m": q[2], "p75_m": q[3], "p95_m": q[4],
            "share_within_agree": float(np.mean(np.abs(d) <= AGREE_M))}


def exposure_class(exposure: np.ndarray) -> np.ndarray:
    out = np.full(len(exposure), None, dtype=object)
    for name, (lo, hi) in EXPOSURE_CLASSES.items():
        out[(exposure > lo) & (exposure <= hi)] = name
    return out


def datum_shift_m(product_dir: Path) -> np.ndarray:
    """Per product point (stations, then nodes), the coastal_rfa source's EGM2008 -> local MSL term."""
    sys.path.insert(0, str(sp.REPO / "preparation"))
    from local_msl import MDT_STATIONS_FILENAME
    from prepare_coastal_rfa import mdt_terms, sample_raster

    cfg = sp.config()
    bc = cfg["boundary_conditions"]
    with xr.open_dataset(sp.production_levels_path()) as ds:
        lon, lat = ds.station_x_coordinate.values, ds.station_y_coordinate.values
    n_stations = pq.ParquetFile(product_dir / "levels.parquet").metadata.num_rows
    geoid = sample_raster(Path(cfg["vertical_datum_correction"]["offset_raster_path"]), lon, lat)
    mdt, offset = mdt_terms(Path(bc["station_inputs_dir"]) / MDT_STATIONS_FILENAME, lon, lat,
                            float(bc["coastrp_min_lat"]))
    shift = cr.local_msl_levels(np.zeros((len(lon), 1)), geoid, mdt, offset)[:, 0]
    if len(shift) != n_stations + pq.ParquetFile(product_dir / POINT_FILES["nodes"]).metadata.num_rows:
        raise ValueError(f"{sp.production_levels_path()} holds other points than {product_dir}")
    return shift


def published_rfa_at_nodes(nodes: pd.DataFrame, points: pd.DataFrame, levels: np.ndarray,
                           shift_m: np.ndarray) -> None:
    """Add the nearest RFA point's published levels (within COAST_KM, else NaN) plus `shift_m` to `nodes`."""
    idx, km = cr.nearest(cr.ball_tree(points.lon, points.lat), nodes.lon, nodes.lat)
    near = km <= COAST_KM
    for rp in TABLE_RPS:
        nodes[f"rfa_rp{rp}_m"] = np.where(near, levels[idx, cr.RFA_RPS.index(rp)] + shift_m, np.nan)
    nodes["rfa_support"] = np.where(near, "nearest point", "none")


def _rows(points: str, n_stations: int) -> slice:
    return slice(n_stations, None) if points == "nodes" else slice(0, n_stations)


def node_inputs(product_dir: Path, rfa_levels: Path | None, rfa: tuple[pd.DataFrame, np.ndarray],
                points: str = "nodes") -> pd.DataFrame:
    """One row per coastline node (or station): levels at TABLE_RPS of the three datasets and the classes.

    Collings et al.: the published `rfa` (points, levels) at the points, or the levels file `rfa_levels` if given.
    Dullaart et al.: a node takes its nearest station's.
    """
    nodes = pd.read_parquet(product_dir / POINT_FILES[points], columns=[
        "lon", "lat", "wave_exposure", *[f"tc_dominant_rp{rp}" for rp in TABLE_RPS],
        *[f"rp{rp}{part}_m" for rp in TABLE_RPS for part in ("", "_no_setup")]])
    stations = pd.read_parquet(product_dir / "levels.parquet",
                               columns=["lon", "lat", *[f"coast_rp_rp{rp}_m" for rp in TABLE_RPS]])
    n_stations = pq.ParquetFile(product_dir / "levels.parquet").metadata.num_rows
    near, _ = cr.nearest(cr.ball_tree(stations.lon, stations.lat), nodes.lon, nodes.lat)
    rows = _rows(points, n_stations)
    if rfa_levels is None:
        published_rfa_at_nodes(nodes, *rfa, datum_shift_m(product_dir)[rows])
    else:
        _source_rfa_at_nodes(nodes, rfa_levels, rows, product_dir)
    for rp in TABLE_RPS:
        nodes[f"prod_rp{rp}_m"] = nodes.pop(f"rp{rp}_m")
        nodes[f"prod_no_setup_rp{rp}_m"] = nodes.pop(f"rp{rp}_no_setup_m")
        nodes[f"coast_rp_rp{rp}_m"] = stations[f"coast_rp_rp{rp}_m"].to_numpy()[near]
    nodes["exposure_class"] = exposure_class(nodes.wave_exposure.to_numpy())
    return nodes


def _source_rfa_at_nodes(nodes: pd.DataFrame, rfa_levels: Path, rows: slice, product_dir: Path) -> None:
    with xr.open_dataset(rfa_levels) as ds:
        x, y = ds.station_x_coordinate.values[rows], ds.station_y_coordinate.values[rows]
        if len(x) != len(nodes) or not (np.allclose(x, nodes.lon) and np.allclose(y, nodes.lat)):
            raise ValueError(f"{rfa_levels} holds other points than {product_dir}: rebuild the RFA source")
        for rp in TABLE_RPS:
            nodes[f"rfa_rp{rp}_m"] = ds[f"storm_tide_rp_{rp:04d}"].values[rows]
        nodes["rfa_support"] = ds["level_source"].values[rows].astype(str)


def in_tile_search(nodes: pd.DataFrame, tiles, buffer_deg: float, min_size_deg: float) -> np.ndarray:
    """True for nodes inside any tile's station search box (lon/lat, not wrapped at the antimeridian)."""
    import geopandas as gpd
    from shapely.geometry import box

    tiles = tiles.to_crs("EPSG:4326")
    boxes = gpd.GeoDataFrame(geometry=[box(*station_search_bounds(tiles.iloc[[i]], buffer_deg, min_size_deg))
                                       for i in range(len(tiles))], crs="EPSG:4326")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
    hit = gpd.sjoin(pts, boxes, how="inner", predicate="intersects").index
    return np.isin(np.arange(len(nodes)), hit)


def tile_nodes(product_dir: Path, rfa_levels: Path | None = None, points: str = "nodes") -> tuple[pd.DataFrame, int]:
    """`node_inputs` of the points inside a tile's search box, the RFA point classes added; and the point count."""
    import geopandas as gpd

    rfa = cr.read_rfa(sp.rfa_path())
    nodes = node_inputs(product_dir, rfa_levels, rfa, points)
    cfg = sp.config()
    bc = cfg["boundary_conditions"]
    used = in_tile_search(nodes, gpd.read_file(cfg["tile_grid"]["path"]), bc["station_search_buffer_deg"],
                          bc["station_search_min_size_deg"])
    log.info("%d of %d %s inside a tile's search box (%d north of 67N among the others)", used.sum(), len(nodes),
             points, int((nodes.lat[~used] > 67).sum()))
    n_all = len(nodes)
    nodes = nodes[used].reset_index(drop=True)
    add_rfa_point_classes(nodes, rfa[0])
    return nodes, n_all


def nodes_note(n_nodes: int, n_all: int, points: str = "nodes") -> str:
    bc = sp.config()["boundary_conditions"]
    noun = "coastline nodes" if points == "nodes" else "COAST-RP/GTSM stations"
    return (f"Points: the {n_nodes} of {n_all} {noun} inside some tile's station search box (tile bbox + "
            f"{bc['station_search_buffer_deg']:g}°, at least {bc['station_search_min_size_deg']:g}° wide), i.e. the "
            f"{points} the tiles can be forced by.")


def datasets_note(rfa_levels: Path | None, points: str = "nodes") -> str:
    rfa = (f"the published levels of the nearest RFA point within {COAST_KM:g} km, datum converted as the "
           "coastal_rfa source does (no smoothing, outlier removal or tail repair)" if rfa_levels is None else
           "the pipeline's coastal_rfa source (2 km smoothing, falling tails repaired, datum converted)")
    if points == "nodes":
        own = ("GFM-ST: the storm-tide product's coastline-node levels (with wave setup); Dullaart et al.: the nearest "
               "product station's Dullaart et al. level (no setup)")
    else:
        own = ("GFM-ST: the storm-tide product's station levels (with wave setup); Dullaart et al.: the station's "
               "Dullaart et al. level (no setup)")
    return f"{own}; Collings et al.: {rfa}. All in local mean sea level."


def add_rfa_point_classes(nodes: pd.DataFrame, points: pd.DataFrame) -> None:
    idx, km = cr.nearest(cr.ball_tree(points.lon, points.lat), nodes.lon, nodes.lat)
    near = km <= COAST_KM
    nodes["rfa_setup"] = np.where(near, np.where(points.setup.to_numpy()[idx] == 1, "yes", "no"), None)
    nodes["rfa_record_type"] = np.where(near, points.record_type.to_numpy()[idx], None)


def add_regions(nodes: pd.DataFrame) -> None:
    import cartopy.io.shapereader as shapereader
    import geopandas as gpd

    regions = gpd.read_file(shapereader.natural_earth("10m", "cultural", "admin_1_states_provinces"))[
        ["name", "adm0_a3", "geometry"]]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs=regions.crs)
    joined = gpd.sjoin_nearest(pts, regions, how="left")
    joined = joined[~joined.index.duplicated()]  # a node equidistant from two regions takes the first
    nodes["region"] = (joined["name"].fillna("?") + ", " + joined["adm0_a3"].fillna("?")).to_numpy()


def diff(nodes: pd.DataFrame, pair: str, rp: int = RP) -> np.ndarray:
    a, b, _ = PAIRS[pair]
    return nodes[f"{a}_rp{rp}_m"].to_numpy() - nodes[f"{b}_rp{rp}_m"].to_numpy()


def pair_tables(nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pd.DataFrame([{"pair": p, "return_period": f"RP{rp}", **summarise(diff(nodes, p, rp))}
                            for p in PAIRS for rp in TABLE_RPS])
    rows = []
    for p in PAIRS:
        for rp in TABLE_RPS:
            d = diff(nodes, p, rp)
            for tc in (False, True):
                for cls in EXPOSURE_CLASSES:
                    sel = (nodes.tc_dominant_rp100.to_numpy() == tc) & (nodes.exposure_class.to_numpy() == cls)
                    rows.append({"pair": p, "return_period": f"RP{rp}", "tc_dominated": tc, "exposure": cls,
                                 **summarise(d[sel])})
    return overall, pd.DataFrame(rows)


def driver_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Collings et al. - GFM-ST at RP by each explanatory class."""
    d = diff(nodes, "Collings et al. − GFM-ST")
    factors = {
        "TC-dominated at RP100": nodes.tc_dominant_rp100.map({True: "yes", False: "no"}),
        "Wave exposure (GFM-ST)": nodes.exposure_class,
        "Setup flag of nearest RFA point": nodes.rfa_setup,
        "Record type of nearest RFA point": nodes.rfa_record_type,
        "RFA level found": nodes.rfa_support.map({"rfa": "within 6 km (3 sigma)",
                                                  "nearest point": f"within {COAST_KM:g} km"}),
    }
    rows = []
    for factor, values in factors.items():
        values = values.to_numpy()
        classes = [v for v in pd.unique(values) if v is not None and v == v]
        if len(classes) < 2:
            continue
        for v in classes:
            rows.append({"factor": factor, "value": str(v), **summarise(d[values == v])})
    return pd.DataFrame(rows)


def region_table(nodes: pd.DataFrame, min_points: int | None = None) -> pd.DataFrame:
    """Per region (min_points or more, default MIN_REGION_NODES): Collings et al. - GFM-ST at RP and its attributes."""
    d = diff(nodes, "Collings et al. − GFM-ST")
    df = nodes.assign(d=d, abs_d=np.abs(d), tc=nodes.tc_dominant_rp100.astype(float),
                      rfa_setup_yes=(nodes.rfa_setup == "yes").astype(float),
                      rfa_gesla=(nodes.rfa_record_type == "gesla").astype(float))
    g = df.groupby("region")
    out = pd.DataFrame({"n": g.size(), "median_m": g.d.median(), "p25_m": g.d.quantile(0.25),
                        "p75_m": g.d.quantile(0.75), "median_abs_m": g.abs_d.median(),
                        f"prod_rp{RP}_median_m": g[f"prod_rp{RP}_m"].median(),
                        f"rfa_rp{RP}_median_m": g[f"rfa_rp{RP}_m"].median(), "share_tc_dominated": g.tc.mean(),
                        "mean_wave_exposure": g.wave_exposure.mean(), "share_rfa_setup": g.rfa_setup_yes.mean(),
                        "share_rfa_gesla": g.rfa_gesla.mean()})
    return out[out.n >= (min_points or MIN_REGION_NODES)].sort_values("median_m")


def ranked_regions(regions: pd.DataFrame) -> pd.DataFrame:
    """N_RANKED regions where Collings et al. is highest, lowest and closest to GFM-ST (smallest median |d|)."""
    return pd.concat([regions.nlargest(N_RANKED, "median_m").assign(group="Collings et al. higher"),
                      regions.nsmallest(N_RANKED, "median_m").assign(group="Collings et al. lower"),
                      regions.nsmallest(N_RANKED, "median_abs_m").assign(group="closest")])


def setup_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Difference summaries per pair, TABLE_RPS, TC dominance and the nearest RFA point's setup flag."""
    rows = []
    for p in PAIRS:
        for rp in TABLE_RPS:
            d = diff(nodes, p, rp)
            for tc in (False, True):
                for flag in SETUP_FLAGS:
                    sel = (nodes.tc_dominant_rp100.to_numpy() == tc) & (nodes.rfa_setup.to_numpy() == flag)
                    rows.append({"pair": p, "return_period": f"RP{rp}", "tc_dominated": tc, "rfa_setup": flag,
                                 **summarise(d[sel])})
    return pd.DataFrame(rows)


def _range_rows(ax, y, rows: pd.DataFrame, style: dict) -> None:
    ax.hlines(y, rows.p25_m, rows.p75_m, color=style["color"], linewidth=1.5)
    ax.plot(rows.median_m, y, ls="none", color=style["color"], marker=style["marker"], ms=4)


def agreement_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Share of points per |difference| class (AGREEMENT_BREAKS_M) for each pair and TABLE_RPS."""
    rows = []
    for pair in PAIRS:
        for rp in TABLE_RPS:
            d = np.abs(diff(nodes, pair, rp))
            d = d[np.isfinite(d)]
            counts = np.histogram(d, AGREEMENT_BREAKS_M)[0]
            rows += [{"pair": pair, "return_period": f"RP{rp}", "abs_difference": label, "n": int(c),
                      "share": c / len(d)} for label, c in zip(AGREEMENT_LABELS, counts)]
    return pd.DataFrame(rows)


def _agreement_bars(ax, agreement: pd.DataFrame, pair: str) -> None:
    colors = rf.plt.get_cmap(AGREEMENT_CMAP)(np.linspace(0.0, 1.0, len(AGREEMENT_LABELS)))
    sub = agreement[agreement.pair == pair]
    x = np.arange(len(CLASS_RPS))
    bottom = np.zeros(len(CLASS_RPS))
    for label, color in zip(AGREEMENT_LABELS, colors):
        share = 100 * sub[sub.abs_difference == label].set_index("return_period").share.reindex(
            [f"RP{rp}" for rp in CLASS_RPS]).to_numpy()
        ax.bar(x, share, bottom=bottom, width=0.7, color=color, linewidth=0, label=label)
        bottom += share
    ax.set_xticks(x, [f"RP{rp}" for rp in CLASS_RPS])
    ax.set_ylim(0, 100)


def figure_agreement(nodes: pd.DataFrame, agreement: pd.DataFrame, by_setup: pd.DataFrame, path: Path,
                     points: str = "nodes") -> None:
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 215 / 25.4))
    rows = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.0, 1.0], hspace=0.6)
    grid = rows[0].subgridspec(1, len(PAIRS), wspace=0.22)
    bars = [fig.add_subplot(grid[0])]
    bars += [fig.add_subplot(grid[k], sharex=bars[0], sharey=bars[0]) for k in range(1, len(PAIRS))]
    for k, (ax, pair) in enumerate(zip(bars, PAIRS)):
        _agreement_bars(ax, agreement, pair)
        if k:
            ax.tick_params(labelleft=False)
        rf.panel_letters(ax, "abc"[k], fontsize=9)
    bars[0].set_ylabel(f"Share of {points} (%)")
    bars[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(AGREEMENT_LABELS),
                   fontsize=7, title="Absolute difference", title_fontsize=7)

    grid = rows[1].subgridspec(1, len(PAIRS), wspace=0.12)
    groups = [(tc, flag) for tc in (False, True) for flag in SETUP_FLAGS]
    xg = np.arange(len(groups))
    offsets = dict(zip(CLASS_RPS, (-0.24, 0.0, 0.24)))
    axes = [fig.add_subplot(grid[0])]
    axes += [fig.add_subplot(grid[k], sharey=axes[0]) for k in range(1, len(PAIRS))]
    for k, (bx, pair) in enumerate(zip(axes, PAIRS)):
        sub_pair = by_setup[by_setup.pair == pair]
        for rp in CLASS_RPS:
            color, marker = RP_STYLES[rp]
            sub = sub_pair[sub_pair.return_period == f"RP{rp}"].set_index(["tc_dominated", "rfa_setup"]).loc[groups]
            bx.errorbar(xg + offsets[rp], sub.median_m, yerr=[sub.median_m - sub.p25_m, sub.p75_m - sub.median_m],
                        ls="none", color=color, marker=marker, ms=3, elinewidth=0.9, capsize=0, label=f"RP{rp}")
        bx.axhline(0, color="0.6", linewidth=0.5)
        bx.axvline(1.5, color="0.8", linewidth=0.5)
        bx.set_xticks(xg, [flag for _, flag in groups])
        for x, text in ((0.5, "no TC"), (2.5, "TC")):
            bx.text(x, 0.98, text, transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=7,
                    color="0.3")
        if k:
            bx.tick_params(labelleft=False)
        rf.panel_letters(bx, "def"[k], fontsize=9)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.12 * (hi - lo))  # room for the TC headers
    axes[0].set_ylabel("Difference (m)")
    axes[1].set_xlabel("Setup flag of the nearest RFA point")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=len(CLASS_RPS), fontsize=7)

    a, b, _ = PAIRS[SCATTER_PAIR]
    xlim = rf.level_limits(*[nodes[f"{b}_rp{rp}_m"] for rp in CLASS_RPS])
    ylim = rf.level_limits(*[nodes[f"{a}_rp{rp}_m"] for rp in CLASS_RPS])
    grid = rows[2].subgridspec(1, len(CLASS_RPS), wspace=0.35)
    for k, rp in enumerate(CLASS_RPS):
        cx = fig.add_subplot(grid[k])
        x, y = nodes[f"{b}_rp{rp}_m"], nodes[f"{a}_rp{rp}_m"]
        rf.density_panel(cx, x, y, xlim, ylim, rf.fit_stats(x, y))
        cx.set_xlabel(f"{DATASET_NAMES[b]} (m)")
        if not k:
            cx.set_ylabel(f"{DATASET_NAMES[a]} (m)")
        rf.panel_letters(cx, "ghi"[k], fontsize=9)
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def _pair_letters(letters: str) -> str:
    return ", ".join(f"{pair} ({letter})" for letter, pair in zip(letters, PAIRS))


def figure_difference_map(nodes: pd.DataFrame, pair: str, path: Path) -> None:
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 112 / 25.4))
    ax = fig.add_axes([0.0, 0.17, 1.0, 0.8], projection=rf.MAP_PROJ)
    sc = rf.global_map(ax, nodes.lon, nodes.lat, diff(nodes, pair, RP), MAP_BREAKS_M, rf.DIFF_CMAP, cbar=False,
                       s=16, cell_deg=MAP_CELL_DEG)
    cax = fig.add_axes([0.15, 0.1, 0.7, 0.03])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both", ticks=MAP_BREAKS_M)
    cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in MAP_BREAKS_M])
    cb.set_label(f"{pair} at RP{RP} (m)")
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def figure_rfa_production(ranked: pd.DataFrame, drivers: pd.DataFrame, path: Path, points: str = "nodes") -> None:
    from matplotlib.lines import Line2D

    st = PAIRS["Collings et al. − GFM-ST"][2]
    fig, (ax, bx) = rf.plt.subplots(1, 2, figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 128 / 25.4),
                                    gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.95})
    handles = [Line2D([], [], ls="none", color=st["color"], marker=st["marker"], ms=4, label="median"),
               Line2D([], [], color=st["color"], linewidth=1.5, label=f"25–75 % of {points}")]
    for a, table, key, label in ((ax, ranked, "group", "region"), (bx, drivers, "factor", "value")):
        y, labels, gaps = [], [], []
        pos = 0
        for name, rows in table.groupby(key, sort=False):
            gaps.append((pos, name))
            for _, r in rows.iterrows():
                y.append(pos + 1)
                labels.append(r[label])
                pos += 1
            pos += 1.5
        y = -np.array(y)
        _range_rows(a, y, table, st)
        a.set_yticks(y, labels, fontsize=6.5)
        for top, name in gaps:
            a.text(0.0, -top - 0.1, name, transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                   color="0.3", fontweight="bold")
        a.axvline(0, color="0.6", linewidth=0.5)
        a.set_ylim(y.min() - 1, 1.0)  # room above the first group header for the panel letter
        a.set_xlabel(f"Collings et al. − GFM-ST at RP{RP} (m)")
        a.legend(handles=handles, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                 ncol=2, handlelength=1.5, columnspacing=1.2)
    rf.panel_letters(ax, "a", fontsize=9, label="Regions, ranked")
    rf.panel_letters(bx, "b", fontsize=9, label="Factor classes")
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-levels", default=None,
                        help="compare the built coastal_rfa source's levels file instead of the published RFA levels")
    parser.add_argument("--points", choices=sorted(POINT_FILES), default="nodes",
                        help="compare at the coastline nodes or at the COAST-RP/GTSM stations (outputs suffixed _stations)")
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    product_dir = sp.product_dir()
    rfa_levels = Path(args.rfa_levels) if args.rfa_levels else None
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    points = args.points
    sfx = "" if points == "nodes" else "_stations"
    unit = points[:-1]
    min_region = MIN_REGION_NODES if points == "nodes" else MIN_REGION_STATIONS
    nodes, n_all = tile_nodes(product_dir, rfa_levels, points)
    add_regions(nodes)
    overall, by_class = pair_tables(nodes)
    by_setup = setup_table(nodes)
    by_setup.to_csv(tables / f"node_pairs_by_setup{sfx}.csv", index=False)
    drivers, regions = driver_table(nodes), region_table(nodes, min_region)
    ranked = ranked_regions(regions).reset_index()
    agreement = agreement_table(nodes)
    agreement.to_csv(tables / f"node_pairs_agreement{sfx}.csv", index=False)
    overall.to_csv(tables / f"node_pairs{sfx}.csv", index=False)
    by_class.to_csv(tables / f"node_pairs_by_class{sfx}.csv", index=False)
    drivers.to_csv(tables / f"node_rfa_production_drivers{sfx}.csv", index=False)
    regions.to_csv(tables / f"node_rfa_production_regions{sfx}.csv")

    rf.apply_style()
    stamp = (f"Product: {product_dir} (modified {os.path.getmtime(product_dir / 'node_levels.parquet'):.0f}); "
             f"Collings et al.: {rfa_levels or sp.rfa_path()}.")
    datasets = datasets_note(rfa_levels, points) + " " + nodes_note(len(nodes), n_all, points)
    share = agreement.set_index(["pair", "return_period", "abs_difference"]).share
    agree = AGREEMENT_LABELS[0]
    falls = all(share[(p, f"RP{TABLE_RPS[-1]}", agree)] < share[(p, f"RP{TABLE_RPS[0]}", agree)] for p in PAIRS)
    scatter_fits = {rp: rf.fit_stats(nodes[f"{PAIRS[SCATTER_PAIR][1]}_rp{rp}_m"], nodes[f"{PAIRS[SCATTER_PAIR][0]}_rp{rp}_m"])
                    for rp in CLASS_RPS}
    path = figures / f"fig04_node_agreement{sfx}"
    figure_agreement(nodes, agreement, by_setup, path, points)
    rf.write_caption(path, [
        f"Agreement within {AGREEMENT_BREAKS_M[1]:g} m {'falls from RP2 to RP1000 for every pair' if falls else 'varies with return period'}; at RP{RP} "
        + ", ".join(f"{p} agree within {AGREEMENT_BREAKS_M[1]:g} m at {100 * share[(p, f'RP{RP}', agree)]:.0f} % "
                    f"of the {points}" for p in PAIRS)
        + f", and Collings et al. spread most against GFM-ST at RP{CLASS_RPS[-1]} (r = "
        f"{scatter_fits[CLASS_RPS[-1]]['pearson_r']:.2f} against {scatter_fits[CLASS_RPS[0]]['pearson_r']:.2f} at "
        f"RP{CLASS_RPS[0]}).",
        datasets,
        f"(a–c) Share of the {points} per absolute difference class for " + _pair_letters("abc") + ", one bar per "
        f"return period (RP{CLASS_RPS[0]}, RP{CLASS_RPS[1]}, RP{CLASS_RPS[2]}): ≤ 0.25, 0.25–0.5, 0.5–1, 1–2, 2–4 and > 4 m, light yellow (close) to "
        f"dark purple (far apart). Shares at every return period in tables/node_pairs_agreement{sfx}.csv.",
        "(d–f) Difference for " + _pair_letters("def") + ", per class of GFM-ST's TC dominance at RP100 (no TC, TC) and "
        f"the setup flag of the nearest RFA point within {COAST_KM:g} km (no, yes; {points} without one left out); "
        f"median (marker) and 25–75 % (bar), shared y axis; values in tables/node_pairs_by_setup{sfx}.csv; light purple circles RP{CLASS_RPS[0]}, mid purple squares "
        f"RP{CLASS_RPS[1]}, dark purple triangles RP{CLASS_RPS[2]}.",
        f"(g–i) {DATASET_NAMES[PAIRS[SCATTER_PAIR][0]]} against "
        f"{DATASET_NAMES[PAIRS[SCATTER_PAIR][1]]} at RP{CLASS_RPS[0]} (g), RP{CLASS_RPS[1]} (h) and RP{CLASS_RPS[2]} (i), shared axes: "
        f"{rf.count_classes_note(points)}; dashed grey: 1:1; black: least-squares line; r: Pearson, ρ: Spearman.",
        stamp,
    ])
    for name, pair in MAP_FIGURES.items():
        path = figures / f"{name}{sfx}"
        figure_difference_map(nodes, pair, path)
        d = diff(nodes, pair, RP)
        d = d[np.isfinite(d)]
        rf.write_caption(path, [
            f"{pair} at RP{RP}: within ±{MAP_BREAKS_M[5]:g} m at {100 * np.mean(np.abs(d) <= MAP_BREAKS_M[5]):.0f} % "
            f"of the {points}, beyond ±{MAP_BREAKS_M[-1]:g} m at {100 * np.mean(np.abs(d) > MAP_BREAKS_M[-1]):.1f} %; "
            f"{pair.split(' − ')[0]} higher at {100 * np.mean(d > 0):.0f} %.",
            datasets,
            f"Median difference of the {points} per {MAP_CELL_DEG:g}° x {MAP_CELL_DEG:g}° cell, larger absolute "
            "differences drawn on top (cells as fig05), in classes ±0.25, ±0.5, ±1, ±2, ±4 m and beyond ±4 m (arrows); red: the first "
            "dataset higher, blue: lower, white: within ±0.25 m. Equal Earth projection (EPSG:8857).",
            stamp,
        ])
    path = figures / f"fig06_rfa_production{sfx}"
    figure_rfa_production(ranked, drivers, path, points)
    rf.write_caption(path, [
        f"Collings et al. and GFM-ST differ most in {ranked[ranked.group == 'Collings et al. higher'].region.iloc[0]} (Collings et al. higher) "
        f"and {ranked[ranked.group == 'Collings et al. lower'].region.iloc[0]} (Collings et al. lower) and agree closest in "
        f"{ranked[ranked.group == 'closest'].region.iloc[0]}; panel (b) shows which {unit} classes carry the "
        "differences.",
        datasets,
        f"(a) Collings et al. − GFM-ST at RP{RP} per state or province (Natural Earth 10m admin-1, each {unit} to the "
        f"nearest; {min_region} {points} or more): the {N_RANKED} with the highest and the lowest median and the "
        f"{N_RANKED} with the smallest median absolute difference; median (circle) and 25–75 % (bar). The attributes "
        "that may explain each (TC share, wave exposure, RFA setup and gauge shares) are in "
        f"tables/node_rfa_production_regions{sfx}.csv.",
        f"(b) The same over all {points} per class: GFM-ST's TC dominance and wave exposure, the setup flag and "
        f"record type of the nearest RFA point (within {COAST_KM:g} km; gesla: regional curves from tide gauges, "
        f"gtsm: from GTSM, non_r: no region), whether an RFA point lay within 6 km (3 sigma) of the {unit}; "
        "a factor with one class only is left out.",
        stamp,
    ])
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
