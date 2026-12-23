"""Score RFA v2, production and COAST-RP against single-site GESLA return levels.

Gauge references from studies/boundary_forcing (gauge_check.parquet, local MSL as the annual-mean
level): the skew-surge/tide convolution of the gauge record ("gauge") and a GEV fit to its annual
maxima ("GEV"). Production is scored with the gauge left out of r and the tide correction (its
leave-one-out levels). Neither dataset is independent of GESLA: RFA v2 builds on GESLA-3.1 records
and production calibrates r and the TC shift on GESLA-4.1. Writes <study>/tables/gauge_scores.csv
and figures/fig05_gauges.{png,pdf,txt}.

Usage:
    python studies/coastal_rfa/gauge_scores.py
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rfa_data as rd  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
RPS = (2, 10, 50, 100)
REFERENCES = {"gauge": "gauge_rp{rp}_m", "GEV": "gev_rp{rp}_m"}


def errors() -> pd.DataFrame:
    gc = pd.read_parquet(sp.gauge_check_path()).reset_index()
    station_ids = pd.read_parquet(sp.product_dir() / "levels.parquet", columns=["station_id"]).station_id
    gc["station_id"] = station_ids.to_numpy()[gc.station.to_numpy()]
    s = rd.unique_ids(rd.load_support()).set_index("station_id")
    gc = gc.join(s[[*(rd.col(f"rfa{v}_lmsl", rp) for v in rd.VARIANTS for rp in RPS), "rfa_n", "rfa_setup_share"]],
                 on="station_id")
    gc = gc[gc.rfa_n > 0]
    rows = []
    for ref, pattern in REFERENCES.items():
        for rp in RPS:
            obs = gc[pattern.format(rp=rp)]
            candidates = {"RFA v2": gc[rd.col("rfaB_lmsl", rp)], "RFA v2 as published": gc[rd.col("rfaA_lmsl", rp)],
                          "Production": gc[f"new_loo_rp{rp}_m"], "COAST-RP": gc[f"coast_rp_rp{rp}_m"]}
            for name, pred in candidates.items():
                e = pred - obs
                rows.append(pd.DataFrame({"file_name": gc.file_name, "reference": ref, "rp": rp, "dataset": name,
                                          "error_m": e, "has_tc": gc.has_tc, "region": gc.region}))
    return pd.concat(rows, ignore_index=True)


def score(err: pd.DataFrame) -> pd.DataFrame:
    g = err.dropna(subset=["error_m"]).groupby(["reference", "rp", "dataset", "has_tc"]).error_m
    return pd.DataFrame({"n": g.size(), "bias_m": g.median(), "mae_m": g.apply(lambda e: e.abs().mean()),
                         "p90_abs_m": g.apply(lambda e: e.abs().quantile(0.9))}).reset_index()


def plot(err: pd.DataFrame, out: Path) -> None:
    rf.apply_style()
    fig, axes = rf.figure(80, ncols=2, sharey=True)
    names = ["RFA v2", "RFA v2 as published", "Production", "COAST-RP"]
    colors = {"RFA v2": rf.DATASET_STYLES["RFA v2"]["color"], "RFA v2 as published": "#56B4E9",
              "Production": rf.DATASET_STYLES["Production"]["color"], "COAST-RP": rf.DATASET_STYLES["COAST-RP"]["color"]}
    e = err[err.reference == "gauge"]
    for ax, tc, letter in ((axes[0], False, "a"), (axes[1], True, "b")):
        for k, name in enumerate(names):
            for r, rp in enumerate(RPS):
                v = e[(e.dataset == name) & (e.rp == rp) & (e.has_tc == tc)].error_m.dropna()
                if len(v) < 5:
                    continue
                x = r + (k - 1.5) * 0.2
                q = v.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_numpy()
                ax.plot([x, x], [q[0], q[4]], color=colors[name], lw=0.6)
                ax.plot([x, x], [q[1], q[3]], color=colors[name], lw=3, solid_capstyle="butt",
                        label=name if r == 0 else None)
                ax.plot(x, q[2], marker="o", ms=2.5, color="white", mec=colors[name], mew=0.6)
        ax.axhline(0, color="0.7", lw=0.5)
        ax.set_xticks(range(len(RPS)), [f"RP{rp}" for rp in RPS])
        ax.set_ylim(-1.0, 1.5)
        n = e[(e.has_tc == tc) & (e.dataset == "RFA v2") & (e.rp == 100)].error_m.notna().sum()
        rf.panel_letters(ax, letter, fontsize=9, label=f"{'cyclone' if tc else 'no-cyclone'} gauges (n = {n})")
    axes[0].set_ylabel("Dataset − gauge level (m)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "As published, RFA v2 lies about 0.45 m above single-site gauge levels at every RP; with the pipeline's MDT "
        "convention shift that bias falls below 0.1 m outside cyclone areas, though its spread stays above production's.",
        "Error = dataset − gauge level (local mean sea level) at GESLA gauges of the boundary-forcing study with an RFA "
        "point within 2 km of their product station. Gauge level: the gauge record's skew-surge/tide convolution "
        "(GEV of annual maxima in the table). Bars: 25-75 % (thick) and 10-90 % (thin), circle the median; axis clipped "
        "at -1 and +1.5 m. Colours: RFA v2 with the MDT convention shift (blue), as published (light blue), production with the "
        "gauge left out (vermilion), COAST-RP (green).",
        "(a) Gauges without a COAST-RP TC part; (b) gauges with one.",
        "Neither RFA v2 (GESLA-3.1 in its regions) nor production (GESLA-4.1 in r and the TC shift) is independent of "
        "these gauges.",
        f"Production build: {sp.production_stamp()}.",
    ])


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    err = errors()
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    score(err).to_csv(tables / "gauge_scores.csv", index=False)
    plot(err, sp.figures_dir() / "fig05_gauges")
    log.info("scored %d gauges", err.file_name.nunique())


if __name__ == "__main__":
    main()
