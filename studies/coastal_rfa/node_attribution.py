"""Map where COAST-RP, production and RFA v2 differ at the tile nodes and attribute the spread to causes.

One figure per pair (fig11a production - COAST-RP, fig11b RFA v2 - production, fig11c RFA v2 -
COAST-RP): the RP100 difference map, each factor's share of the node-to-node variance across the return
periods of node_comparison.TABLE_RPS, and the difference per class of the four leading factors across
them. Shares are Shapley values of the R² of a linear model on the factors' classes (Lindeman, Merenda and
Gold, 1980): variance two factors explain together is split between them, and the shares add up to the
model's R². Factors, per point: production's wave exposure and ERA5 Hs (wave setup), production's TC
dominance and COAST-RP's TC-over-ETC level at each return period (cyclones), the gauge-to-GTSM surge ratio
r and where it came from (production's gauge correction), the FES2022 MHWS (tidal range; RFA scales its
index flood with the FES2022 tidal range), the pair's mean level (the mean, not either dataset alone, so a
dataset's own errors do not make the trend; Bland and Altman, 1986), and the nearest RFA point's setup
flag and record type. Station attributes come from the nearest product station, Hs from the nearest wave-climate cell.
RFA v2 as in node_comparison: the published levels, datum converted, unless --rfa-levels is given;
--points stations runs it at the COAST-RP/GTSM stations (outputs suffixed _stations).
Writes <study>/tables/node_attribution_*.csv and <study>/figures/fig11a-c.

Usage:
    python studies/coastal_rfa/node_attribution.py [--rfa-levels <coastal_rfa product_dir>/GFM_storm_tide_levels.nc]
        [--points nodes|stations] [--out-dir DIR]
"""

import argparse
import logging
import sys
from pathlib import Path

from math import factorial

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import node_comparison as nc  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import coastal_rfa as cr  # noqa: E402

log = logging.getLogger(__name__)
RPS = nc.TABLE_RPS
MAP_RP = nc.RP
N_KEY_FACTORS = 4
MIN_CLASS_POINTS = 30
CELL_DEG = 3.0
N_QUANTILE_BINS = 5
DIFF_BREAKS = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]
DIFF_TICKS = [-1.0, -0.5, -0.1, 0.1, 0.5, 1.0]
TC_OVER_ETC_BREAKS = [-np.inf, 0.0, 0.5, np.inf]
NO_VALUE = "none"
LEVEL_FACTOR = "Level, pair mean (m)"
ORDINAL_FACTORS = ("Wave exposure", "ERA5 Hs p99 (m)", "COAST-RP TC − ETC", "Surge ratio r", "MHWS (m)",
                   LEVEL_FACTOR)
KEY_COLORS = ("#E69F00", "#56B4E9", "#009E73", "#CC79A7")
KEY_MARKERS = ("o", "s", "^", "D")
CLASS_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
FIGURES = {
    "fig11a_production_minus_coast_rp": "Production − COAST-RP",
    "fig11b_rfa_minus_production": "RFA v2 − production",
    "fig11c_rfa_minus_coast_rp": "RFA v2 − COAST-RP",
}


def quantile_classes(x: np.ndarray, unit: str = "", ordinal: bool = False) -> np.ndarray:
    """N_QUANTILE_BINS equal-count classes of `x` labelled by their range (or Q1..Qn); NaN -> NO_VALUE."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), NO_VALUE, dtype=object)
    ok = np.isfinite(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, N_QUANTILE_BINS + 1)))
    k = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    labels = np.array([f"{lo:.2f}–{hi:.2f}{unit}".replace("-", "−") for lo, hi in zip(edges[:-1], edges[1:])],
                      dtype=object)
    if ordinal:
        labels = np.array([f"Q{k + 1}" + (" lowest" if k == 0 else " highest" if k == len(labels) - 1 else "")
                           for k in range(len(labels))], dtype=object)
    out[ok] = labels[k]
    return out


def add_context(nodes: pd.DataFrame, product_dir: Path, wave_climate: pd.DataFrame) -> None:
    """Add the nearest station's r, FES2022 MHWS and COAST-RP TC-over-ETC level, and the nearest wave cell's Hs."""
    stations = pd.read_parquet(product_dir / "levels.parquet", columns=[
        "lon", "lat", "r", "mhws_fes2022_m", *[f"coast_rp_{part}_rp{rp}_m" for rp in RPS for part in ("etc", "tc")]])
    near, _ = cr.nearest(cr.ball_tree(stations.lon, stations.lat), nodes.lon, nodes.lat)
    st = stations.iloc[near].reset_index(drop=True)
    nodes["gauge_ratio_r"] = st.r.to_numpy()
    nodes["mhws_m"] = st.mhws_fes2022_m.to_numpy()
    for rp in RPS:
        nodes[f"coast_rp_tc_over_etc_rp{rp}_m"] = (st[f"coast_rp_tc_rp{rp}_m"] - st[f"coast_rp_etc_rp{rp}_m"]).to_numpy()
    cell, _ = cr.nearest(cr.ball_tree(wave_climate.lon, wave_climate.lat), nodes.lon, nodes.lat)
    nodes["hs_p99_m"] = wave_climate.hs_p99_m.to_numpy()[cell]


def pair_mean_level_m(nodes: pd.DataFrame, pair: str, rp: int) -> np.ndarray:
    """Mean of the pair's two RP levels: the level size, neither dataset's alone."""
    a, b, _ = nc.PAIRS[pair]
    return 0.5 * (nodes[f"{a}_rp{rp}_m"] + nodes[f"{b}_rp{rp}_m"]).to_numpy()


def factor_classes(nodes: pd.DataFrame, pair: str, rp: int) -> dict[str, np.ndarray]:
    """Class label per node of each explanatory factor at `rp`, missing values as NO_VALUE."""
    tc_over = nodes[f"coast_rp_tc_over_etc_rp{rp}_m"].to_numpy()
    tc_class = np.full(len(nodes), "no TC part", dtype=object)
    ok = np.isfinite(tc_over)
    tc_class[ok] = np.array(["< 0 m", "0–0.5 m", "> 0.5 m"], dtype=object)[
        np.searchsorted(TC_OVER_ETC_BREAKS, tc_over[ok], side="right") - 1]

    def labels(values, mapping=None):
        v = pd.Series(values, dtype=object)
        if mapping:
            v = v.map(mapping)
        return v.where(v.notna(), NO_VALUE).to_numpy(dtype=object)

    return {
        "Wave exposure": labels(nodes.exposure_class, {k: f"{nc.EXPOSURE_LETTERS[k]} {k}" for k in
                                                       nc.EXPOSURE_CLASSES}),
        "ERA5 Hs p99 (m)": quantile_classes(nodes.hs_p99_m),
        "RFA setup flag": labels(nodes.rfa_setup),
        "TC-dominated": labels(nodes[f"tc_dominant_rp{rp}"], {True: "yes", False: "no"}),
        "COAST-RP TC − ETC": tc_class,
        "Surge ratio r": quantile_classes(nodes.gauge_ratio_r),
        "Source of r": labels(nodes.flag_fallback_r, {True: "regional fallback", False: "own gauges"}),
        "MHWS (m)": quantile_classes(nodes.mhws_m),
        LEVEL_FACTOR: quantile_classes(pair_mean_level_m(nodes, pair, rp), ordinal=True),
        "RFA record type": labels(nodes.rfa_record_type),
    }


def _dummies(classes: np.ndarray) -> np.ndarray:
    values = pd.unique(classes)
    return (classes[:, None] == values[None, 1:]).astype(np.float64)


def explained_spread(d: np.ndarray, factors: dict[str, np.ndarray]) -> pd.DataFrame:
    """Each factor's Shapley share of the variance of `d`, and its alone and unique shares.

    R²(S): a linear model on the classes of the factors in S. shapley: the factor's gain in R² averaged
    over every order of adding the factors (the shares add up to R² of all factors). alone: R²({factor}).
    unique: R²(all) - R²(all but the factor).
    """
    ok = np.isfinite(d)
    d = d[ok]
    names = list(factors)
    blocks = [_dummies(factors[k][ok]) for k in names]
    design = np.column_stack([np.ones(len(d)), *blocks])
    gram, xty = design.T @ design, design.T @ d
    sst = np.sum((d - d.mean()) ** 2)
    base = len(d) * d.mean() ** 2
    cols, start = [], 1
    for blk in blocks:
        cols.append(np.arange(start, start + blk.shape[1]))
        start += blk.shape[1]
    p = len(names)
    r2 = np.zeros(1 << p)
    for mask in range(1, 1 << p):
        c = np.concatenate([[0], *[cols[j] for j in range(p) if mask >> j & 1]])
        coef = np.linalg.lstsq(gram[np.ix_(c, c)], xty[c], rcond=None)[0]
        r2[mask] = (coef @ xty[c] - base) / sst
    weight = [factorial(k) * factorial(p - k - 1) / factorial(p) for k in range(p)]
    full = (1 << p) - 1
    rows = []
    for j, name in enumerate(names):
        bit = 1 << j
        shapley = sum(weight[bin(m).count("1")] * (r2[m | bit] - r2[m]) for m in range(1 << p) if not m & bit)
        rows.append({"factor": name, "shapley": shapley, "alone": r2[bit], "unique": r2[full] - r2[full & ~bit]})
    return pd.DataFrame(rows).assign(all_factors=r2[full]).sort_values("shapley", ascending=False)


_NAMED_ORDER = (NO_VALUE, "no TC part", "no", "yes", "S sheltered", "M moderate", "E exposed")


def _class_order(value: str) -> tuple:
    if value in _NAMED_ORDER:
        return (0, _NAMED_ORDER.index(value), value)
    v = value.replace("−", "-").strip(" m")
    if v.startswith("<"):
        return (1, -np.inf, value)
    if v.startswith(">"):
        return (1, float(v[1:].strip()) + 1e-9, value)
    try:
        return (1, float(v.split("–")[0]), value)
    except ValueError:
        return (2, 0.0, value)


def class_table(d: np.ndarray, factors: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, cls in factors.items():
        for value in sorted(pd.unique(cls), key=_class_order):
            rows.append({"factor": name, "class": value, **nc.summarise(d[cls == value])})
    return pd.DataFrame(rows)


def key_factors(explained: pd.DataFrame) -> list[str]:
    """The N_KEY_FACTORS factors with the largest Shapley share averaged over the return periods."""
    return list(explained.groupby("factor").shapley.mean().sort_values(ascending=False).index[:N_KEY_FACTORS])


def _spread_labels(y: np.ndarray, gap: float) -> np.ndarray:
    order = np.argsort(y)
    out = np.array(y, dtype=float)
    for i in range(1, len(order)):
        out[order[i]] = max(out[order[i]], out[order[i - 1]] + gap)
    return out


def _rp_axis(ax) -> np.ndarray:
    x = np.arange(len(RPS))
    ax.set_xticks(x, [str(rp) for rp in RPS])
    return x


def figure_pair(nodes: pd.DataFrame, pair: str, explained: pd.DataFrame, classes: pd.DataFrame,
                path: Path) -> list[str]:
    """Draw one pair's figure; returns the key factors shown in (c)-(f)."""
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 235 / 25.4))
    rows = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.6, 1.05], hspace=0.28)
    ax = fig.add_subplot(rows[0], projection=rf.MAP_PROJ)
    sc = rf.global_map(ax, nodes.lon, nodes.lat, nc.diff(nodes, pair, MAP_RP), DIFF_BREAKS, rf.DIFF_CMAP,
                       cbar=False, s=7, cell_deg=CELL_DEG)
    rf.panel_letters(ax, "a", fontsize=9, label=f"{pair}, RP{MAP_RP}")
    cb = fig.colorbar(sc, ax=[ax], orientation="vertical", fraction=0.025, pad=0.02, extend="both", shrink=0.8,
                      ticks=DIFF_TICKS)
    cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in DIFF_TICKS])
    cb.set_label(f"Difference at RP{MAP_RP} (m)")

    key = key_factors(explained)
    bx = fig.add_subplot(rows[1].subgridspec(1, 2, width_ratios=[1.0, 0.32], wspace=0.0)[0])
    x = _rp_axis(bx)
    ends = {}
    for factor, rows_f in explained.groupby("factor"):
        share = 100 * rows_f.set_index("return_period").shapley.reindex([f"RP{rp}" for rp in RPS]).to_numpy()
        if factor in key:
            k = key.index(factor)
            bx.plot(x, share, color=KEY_COLORS[k], marker=KEY_MARKERS[k], ms=4, linewidth=1.2, zorder=3)
            ends[factor] = share[-1]
        else:
            bx.plot(x, share, color="0.75", linewidth=0.6, zorder=1)
    total = 100 * explained.groupby("return_period").all_factors.first().reindex([f"RP{rp}" for rp in RPS])
    bx.plot(x, total.to_numpy(), color="0.2", linestyle="--", linewidth=0.8)
    ends["all factors"] = total.iloc[-1]
    names = list(ends)
    lo, hi = bx.get_ylim()
    for name, y in zip(names, _spread_labels(np.array([ends[n] for n in names]), 0.07 * (hi - lo))):
        color = KEY_COLORS[key.index(name)] if name in key else "0.2"
        bx.annotate(name, (x[-1], ends[name]), xytext=(x[-1] + 0.25, y), fontsize=6.5, color=color, va="center",
                    annotation_clip=False)
    bx.set_ylim(0, None)
    bx.set_xlabel("Return period (years)")
    bx.set_ylabel("Share of variance (%)")
    rf.panel_letters(bx, "b", fontsize=8)

    grid = rows[2].subgridspec(2, 2, hspace=0.6, wspace=0.95)
    axes = []
    for k, factor in enumerate(key):
        cx = fig.add_subplot(grid[k // 2, k % 2], sharey=axes[0] if axes else None)
        axes.append(cx)
        x = _rp_axis(cx)
        sub = classes[(classes.factor == factor) & (classes.n >= MIN_CLASS_POINTS)]
        values = sorted(pd.unique(sub["class"]), key=_class_order)
        real = [v for v in values if v != NO_VALUE]
        palette = (rf.plt.cm.viridis(np.linspace(0.0, 0.85, len(real))) if factor in ORDINAL_FACTORS
                   else CLASS_COLORS[:len(real)])
        for value in values:
            med = sub[sub["class"] == value].set_index("return_period").median_m.reindex(
                [f"RP{rp}" for rp in RPS]).to_numpy()
            if value == NO_VALUE:
                cx.plot(x, med, color="0.6", linestyle="--", linewidth=0.8, label=value)
            else:
                cx.plot(x, med, color=palette[real.index(value)], marker="o", ms=2.5, linewidth=1.0, label=value)
        cx.axhline(0, color="0.6", linewidth=0.5)
        cx.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.5)
        if k % 2 == 0:
            cx.set_ylabel("Difference (m)")
        if k // 2 == 1:
            cx.set_xlabel("Return period (years)")
        rf.panel_letters(cx, "cdef"[k], fontsize=8, label=factor)
    rf.save_figure(fig, path)
    rf.plt.close(fig)
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-levels", default=None,
                        help="compare the built coastal_rfa source's levels file instead of the published RFA levels")
    parser.add_argument("--points", choices=sorted(nc.POINT_FILES), default="nodes",
                        help="attribute at the coastline nodes or at the COAST-RP/GTSM stations (outputs suffixed _stations)")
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
    nodes, n_all = nc.tile_nodes(product_dir, rfa_levels, points)
    add_context(nodes, product_dir, pd.read_parquet(sp.data_dir() / "wave_climate.parquet"))
    rf.apply_style()
    all_explained, all_classes = [], []
    for name, pair in FIGURES.items():
        explained, classes = [], []
        for rp in RPS:
            d = nc.diff(nodes, pair, rp)
            factors = factor_classes(nodes, pair, rp)
            explained.append(explained_spread(d, factors).assign(pair=pair, return_period=f"RP{rp}"))
            classes.append(class_table(d, factors).assign(pair=pair, return_period=f"RP{rp}"))
        explained, classes = pd.concat(explained), pd.concat(classes)
        all_explained.append(explained)
        all_classes.append(classes)
        path = figures / f"{name}{sfx}"
        key = figure_pair(nodes, pair, explained, classes, path)
        lead = explained[explained.factor == key[0]].set_index("return_period").shapley
        rf.write_caption(path, [
            f"{pair}: \"{key[0]}\" carries the largest share of the {unit}-to-{unit} variance averaged over the "
            f"return periods ({100 * lead.min():.0f}–{100 * lead.max():.0f} %), followed by "
            + ", ".join(f"\"{k}\"" for k in key[1:]) + ".",
            nc.datasets_note(rfa_levels, points) + " " + nc.nodes_note(len(nodes), n_all, points),
            f"(a) {pair} at RP{MAP_RP}, median per {CELL_DEG:g}° x {CELL_DEG:g}° cell; diverging scale centred on 0, "
            "white within ±0.1 m, arrows beyond ±1 m. Equal Earth projection (EPSG:8857).",
            f"(b) Share of the variance of the {unit} differences each factor explains, per return period: the "
            "Shapley value of the R² of a linear model on all factors' classes (the factor's gain in R² averaged "
            "over every order of adding the factors, so variance two factors explain together is split between "
            f"them and the shares add up to the R² of all factors, dashed). Coloured: the {N_KEY_FACTORS} factors "
            "with the largest share averaged over the return periods; grey: the others (tables/"
            f"node_attribution_explained{sfx}.csv). Continuous factors in five equal-count classes. Wave exposure: "
            "production's setup weight (S ≤ 0.1, M 0.1–0.5, E > 0.5); ERA5 Hs p99: 99th percentile of the nearest "
            "wave-climate cell; TC-dominated: production's flag at each return period; COAST-RP TC − ETC: COAST-RP's "
            "TC level minus its ETC level at each return period at the nearest station (no TC part outside the TC "
            "basins); surge ratio r: production's ratio of gauge to GTSM skew surge at the nearest station, and "
            "whether it came from the station's own gauges or the regional fallback; MHWS: FES2022 mean high water "
            "springs at the nearest station (the atlas RFA takes its tidal range from); level, pair mean: the mean "
            "of the pair's two levels at each return period, in quintiles per return period (a difference that "
            f"grows with it means the first dataset of the pair varies more between {points} than the second); RFA "
            f"flag and record type of the nearest RFA point within {nc.COAST_KM:g} km (gesla: tide-gauge regions, "
            "gtsm: GTSM-ERA5 regions, non_r: no region, nearest GTSM-ERA5 record).",
            "(c–f) Median difference per class of the key factors across the return periods; ordered classes from "
            f"dark to light; none (dashed grey): no value; classes with fewer than {MIN_CLASS_POINTS} {points} at a "
            f"return period left out there. Spread and {unit} counts per class in "
            f"tables/node_attribution_classes{sfx}.csv.",
        ])
    pd.concat(all_explained).to_csv(tables / f"node_attribution_explained{sfx}.csv", index=False)
    pd.concat(all_classes).to_csv(tables / f"node_attribution_classes{sfx}.csv", index=False)
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
