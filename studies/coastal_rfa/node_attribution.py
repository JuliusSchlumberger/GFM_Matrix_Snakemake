"""Map where Dullaart et al., GFM-ST and Collings et al. differ at the tile nodes and attribute the spread to causes.

One figure per pair (fig05a GFM-ST - Dullaart et al., fig05b Collings et al. - GFM-ST, fig05c Collings et al. -
Dullaart et al.): the RP100 difference map, each factor's share of the node-to-node variance across the return
periods of node_comparison.TABLE_RPS, and the difference per class of the three leading factors across
the return periods. Shares are Shapley values of the R² of a linear model on the factors' classes (Lindeman, Merenda and
Gold, 1980): variance two factors explain together is split between them, and the shares add up to the
model's R². Wave setup enters per pair as the difference it can make: GFM-ST - Dullaart et al. the setup
GFM-ST adds (GFM-ST with minus without setup; Dullaart et al. has none), Collings et al. - GFM-ST how far the
RFA setup flag (1 or 0) and GFM-ST's wave exposure (0 to 1) disagree, Collings et al. - Dullaart et al. the RFA setup
flag. Further factors (PAIR_FACTORS): GFM-ST's TC dominance at each return period in every pair;
for GFM-ST - Dullaart et al. also Dullaart et al.'s TC-over-ETC level and the FES2022 MHWS (GFM-ST scales the tide with gauges); for the RFA pairs the nearest RFA
point's record type. Station
attributes come from the nearest product station.
Collings et al. as in node_comparison: the published levels, datum converted, unless --rfa-levels is given;
--points stations runs it at the COAST-RP/GTSM stations (outputs suffixed _stations).
Writes <study>/tables/node_attribution_*.csv and <study>/figures/fig05a-c.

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
N_KEY_FACTORS = 3  # with the shares, (b)-(e) fill a 2 x 2 grid
KEY_CELLS = ((0, 1), (1, 0), (1, 1))
LEGEND_SHORT_LABEL = 14  # characters; longer labels get two legend columns
MIN_CLASS_POINTS = 30
CELL_DEG = 3.0
N_QUANTILE_BINS = 5
DIFF_BREAKS = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]
DIFF_TICKS = [-1.0, -0.5, -0.1, 0.1, 0.5, 1.0]
TC_OVER_ETC_BREAKS = [-np.inf, 0.0, 0.5, np.inf]
NO_VALUE = "none"
SETUP_ADDED_FACTOR = "Setup GFM-ST adds"
SETUP_ADDED_BREAKS_M = [-np.inf, 0.01, 0.1, 0.25, 0.5, np.inf]
SETUP_ADDED_LABELS = ("< 0.01 m", "0.01–0.1 m", "0.1–0.25 m", "0.25–0.5 m", "> 0.5 m")
SETUP_DISAGREEMENT_FACTOR = "Setup disagreement"
SETUP_DISAGREEMENT_BREAKS = [-np.inf, -0.5, -0.1, 0.1, 0.5, np.inf]
SETUP_DISAGREEMENT_LABELS = ("< −0.5 GFM-ST more", "−0.5 to −0.1", "−0.1 to 0.1 agree", "0.1 to 0.5",
                             "> 0.5 RFA more")
RFA_FLAG_FACTOR = "RFA setup flag"
ORDINAL_FACTORS = (SETUP_ADDED_FACTOR, SETUP_DISAGREEMENT_FACTOR, "Dullaart et al. TC − ETC", "MHWS (m)")
RFA_PAIR_FACTORS = ("TC-dominated", "RFA record type")
PAIR_FACTORS = {  # besides each pair's setup factor (`setup_classes`)
    "GFM-ST − Dullaart et al.": ("TC-dominated", "Dullaart et al. TC − ETC", "MHWS (m)"),
    "Collings et al. − GFM-ST": RFA_PAIR_FACTORS,
    "Collings et al. − Dullaart et al.": RFA_PAIR_FACTORS,
}
FACTOR_NOTES = {
    "TC-dominated": "TC-dominated: GFM-ST's flag at each return period (its level set by the STORM cyclone "
                    "rate, which the RFA records do not hold)",
    "Dullaart et al. TC − ETC": "Dullaart et al. TC − ETC: Dullaart et al.'s TC level minus its ETC level at each return period at "
                         "the nearest station (no TC part outside the TC basins)",
    "MHWS (m)": "MHWS: FES2022 mean high water springs at the nearest station (the tidal range GFM-ST's "
                "gauge-scaled tide works on)",
    "RFA record type": "RFA record type of the nearest RFA point within {km:g} km (gesla: tide-gauge regions, "
                       "gtsm: GTSM-ERA5 regions, non_r: no region, nearest GTSM-ERA5 record)",
}
KEY_COLORS = ("#E69F00", "#56B4E9", "#009E73", "#CC79A7")
KEY_MARKERS = ("o", "s", "^", "D")
CLASS_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
SETUP_NOTES = {
    "GFM-ST − Dullaart et al.": "setup GFM-ST adds, GFM-ST with minus without wave setup at each return "
                             "period (Dullaart et al. has none), in classes < 0.01, 0.01–0.1, 0.1–0.25, 0.25–0.5 and "
                             "> 0.5 m",
    "Collings et al. − GFM-ST": "setup disagreement, the RFA setup flag of the nearest RFA point (1 yes, 0 no) minus GFM-ST's wave "
                           "exposure (0 to 1, the weight of its setup model), in classes < −0.5 (GFM-ST sees "
                           "more setup relevance), −0.5 to −0.1, −0.1 to 0.1 (agree), 0.1 to 0.5 and > 0.5 (the "
                           "RFA sees more)",
    "Collings et al. − Dullaart et al.": "RFA setup flag of the nearest RFA point (Dullaart et al. has no setup)",
}
FIGURES = {
    "fig05a_production_minus_coast_rp": "GFM-ST − Dullaart et al.",
    "fig05b_rfa_minus_production": "Collings et al. − GFM-ST",
    "fig05c_rfa_minus_coast_rp": "Collings et al. − Dullaart et al.",
}


def quantile_classes(x: np.ndarray, unit: str = "", ordinal: bool = False) -> np.ndarray:
    """N_QUANTILE_BINS equal-count classes of `x` labelled by their range (or Q1..Qn); NaN -> NO_VALUE."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), NO_VALUE, dtype=object)
    ok = np.isfinite(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, N_QUANTILE_BINS + 1)))
    if len(edges) < 2:
        out[ok] = f"{edges[0]:.2f}{unit}".replace("-", "−") if len(edges) else NO_VALUE
        return out
    k = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    labels = np.array([f"{lo:.2f}–{hi:.2f}{unit}".replace("-", "−") for lo, hi in zip(edges[:-1], edges[1:])],
                      dtype=object)
    if ordinal:
        labels = np.array([f"Q{k + 1}" + (" lowest" if k == 0 else " highest" if k == len(labels) - 1 else "")
                           for k in range(len(labels))], dtype=object)
    out[ok] = labels[k]
    return out


def add_context(nodes: pd.DataFrame, product_dir: Path) -> None:
    """Add the nearest station's FES2022 MHWS and Dullaart et al. TC-over-ETC level."""
    stations = pd.read_parquet(product_dir / "levels.parquet", columns=[
        "lon", "lat", "mhws_fes2022_m", *[f"coast_rp_{part}_rp{rp}_m" for rp in RPS for part in ("etc", "tc")]])
    near, _ = cr.nearest(cr.ball_tree(stations.lon, stations.lat), nodes.lon, nodes.lat)
    st = stations.iloc[near].reset_index(drop=True)
    nodes["mhws_m"] = st.mhws_fes2022_m.to_numpy()
    for rp in RPS:
        nodes[f"coast_rp_tc_over_etc_rp{rp}_m"] = (st[f"coast_rp_tc_rp{rp}_m"] - st[f"coast_rp_etc_rp{rp}_m"]).to_numpy()


def binned_classes(x: np.ndarray, breaks: list[float], names: tuple[str, ...]) -> np.ndarray:
    """Label of the `breaks` interval each value falls in; NaN -> NO_VALUE."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), NO_VALUE, dtype=object)
    ok = np.isfinite(x)
    out[ok] = np.array(names, dtype=object)[np.searchsorted(breaks, x[ok], side="right") - 1]
    return out


def setup_classes(nodes: pd.DataFrame, pair: str, rp: int) -> dict[str, np.ndarray]:
    """The wave-setup factor of `pair` at `rp` (see the module docstring)."""
    a, b, _ = nc.PAIRS[pair]
    if {a, b} == {"prod", "coast_rp"}:
        added = nodes[f"prod_rp{rp}_m"].to_numpy() - nodes[f"prod_no_setup_rp{rp}_m"].to_numpy()
        return {SETUP_ADDED_FACTOR: binned_classes(added, SETUP_ADDED_BREAKS_M, SETUP_ADDED_LABELS)}
    flag = pd.Series(nodes.rfa_setup, dtype=object).map({"yes": 1.0, "no": 0.0}).to_numpy(dtype=float)
    if {a, b} == {"rfa", "prod"}:
        disagreement = flag - nodes.wave_exposure.to_numpy(dtype=float)
        return {SETUP_DISAGREEMENT_FACTOR: binned_classes(disagreement, SETUP_DISAGREEMENT_BREAKS,
                                                          SETUP_DISAGREEMENT_LABELS)}
    return {RFA_FLAG_FACTOR: binned_classes(flag, [-np.inf, 0.5, np.inf], ("no", "yes"))}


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

    candidates = {
        "TC-dominated": lambda: labels(nodes[f"tc_dominant_rp{rp}"], {True: "yes", False: "no"}),
        "Dullaart et al. TC − ETC": lambda: tc_class,
        "MHWS (m)": lambda: quantile_classes(nodes.mhws_m),
        "RFA record type": lambda: labels(nodes.rfa_record_type),
    }
    classes = {**setup_classes(nodes, pair, rp), **{name: candidates[name]() for name in PAIR_FACTORS[pair]}}
    constant = [name for name, c in classes.items() if len(pd.unique(c)) < 2]
    if constant:
        log.info("%s RP%d: no spread in %s, left out", pair, rp, ", ".join(constant))
    return {name: c for name, c in classes.items() if name not in constant}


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


_NAMED_ORDER = (NO_VALUE, "no TC part", "no", "yes", *SETUP_DISAGREEMENT_LABELS)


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


def _legend_below(ax) -> None:
    labels = ax.get_legend_handles_labels()[1]
    ncol = min(len(labels), 3 if max(len(t) for t in labels) <= LEGEND_SHORT_LABEL else 2)
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=ncol,
              handlelength=1.5, columnspacing=1.2)


def _rp_axis(ax) -> np.ndarray:
    x = np.arange(len(RPS))
    ax.set_xticks(x, [str(rp) for rp in RPS])
    return x


def figure_pair(nodes: pd.DataFrame, pair: str, explained: pd.DataFrame, classes: pd.DataFrame,
                path: Path) -> list[str]:
    """Draw one pair's figure; returns the key factors shown in (c)-(e)."""
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 225 / 25.4))
    rows = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.18)
    grid = rows[1].subgridspec(2, 2, hspace=1.05, wspace=0.3)
    ax = fig.add_subplot(rows[0], projection=rf.MAP_PROJ)
    sc = rf.global_map(ax, nodes.lon, nodes.lat, nc.diff(nodes, pair, MAP_RP), DIFF_BREAKS, rf.DIFF_CMAP,
                       cbar=False, s=7, cell_deg=CELL_DEG)
    rf.panel_letters(ax, "a", fontsize=9, label=f"{pair}, RP{MAP_RP}")
    cb = fig.colorbar(sc, ax=[ax], orientation="vertical", fraction=0.025, pad=0.02, extend="both", shrink=0.8,
                      ticks=DIFF_TICKS)
    cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in DIFF_TICKS])
    cb.set_label(f"Difference at RP{MAP_RP} (m)")

    key = key_factors(explained)
    bx = fig.add_subplot(grid[0, 0])
    x = _rp_axis(bx)
    total = 100 * explained.groupby("return_period").all_factors.first().reindex([f"RP{rp}" for rp in RPS])
    bx.plot(x, total.to_numpy(), color="0.2", linestyle="--", linewidth=0.8, label="all factors")
    for k, factor in enumerate(key):
        share = 100 * explained[explained.factor == factor].set_index("return_period").shapley.reindex(
            [f"RP{rp}" for rp in RPS]).to_numpy()
        bx.plot(x, share, color=KEY_COLORS[k], marker=KEY_MARKERS[k], ms=4, linewidth=1.2, zorder=3, label=factor)
    others = sorted(set(explained.factor) - set(key))
    for i, factor in enumerate(others):
        share = 100 * explained[explained.factor == factor].set_index("return_period").shapley.reindex(
            [f"RP{rp}" for rp in RPS]).to_numpy()
        bx.plot(x, share, color="0.75", linewidth=0.6, zorder=1, label="other factors" if i == 0 else None)
    bx.set_ylim(0, None)
    bx.set_xlabel("Return period (years)")
    bx.set_ylabel("Share of variance (%)")
    _legend_below(bx)
    rf.panel_letters(bx, "b", fontsize=8, label="Variance explained per factor")

    axes = []
    for k, factor in enumerate(key):
        row, col = KEY_CELLS[k]
        cx = fig.add_subplot(grid[row, col], sharey=axes[0] if axes else None)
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
        cx.set_ylabel("Difference (m)")
        cx.set_xlabel("Return period (years)")
        _legend_below(cx)
        rf.panel_letters(cx, "cde"[k], fontsize=8, label=factor)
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
    add_context(nodes, product_dir)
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
        shown = set(explained.factor)
        notes = [SETUP_NOTES[pair]] + [FACTOR_NOTES[f].format(km=nc.COAST_KM) for f in PAIR_FACTORS[pair] if f in shown]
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
            f"node_attribution_explained{sfx}.csv). Continuous factors in five equal-count classes unless "
            "named. Factors: " + "; ".join(notes) + ".",
            "(c–e) Median difference per class of the key factors across the return periods; ordered classes from "
            f"dark to light; none (dashed grey): no value; classes with fewer than {MIN_CLASS_POINTS} {points} at a "
            f"return period left out there. Spread and {unit} counts per class in "
            f"tables/node_attribution_classes{sfx}.csv.",
        ])
    pd.concat(all_explained).to_csv(tables / f"node_attribution_explained{sfx}.csv", index=False)
    pd.concat(all_classes).to_csv(tables / f"node_attribution_classes{sfx}.csv", index=False)
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
