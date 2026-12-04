"""Score the storm-tide product's own hydrographs against the gauge events of `generator_validation.py`.

The station nearest each quality gauge (same GTSM point) is compared with the gauge's annual maxima of
the same RP window, as in the acceptance test; a case (spring-range class x RP) passes when the medians
of T(0.25), T(0.5) and nb24 lie within TOLERANCE of the gauges'. Writes <out-dir>/gauge_scores.parquet
and gauge_acceptance.csv.

Usage:
    python studies/boundary_forcing/product_gauge_scores.py --product-dir <storm_tide_product_dir> --out-dir <dir>
        [--sources-dir <study>/level_sources] [--tag _1950]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator_validation import RANGE_BINS, TARGET_RPS, hourly_profile, profile_measures  # noqa: E402
from logs import configure_logging  # noqa: E402
from storm_tide_product import RPS  # noqa: E402
from study_paths import study_dir  # noqa: E402

TOLERANCE = 0.15
MEASURES = ("t025_hr", "t05_hr", "nb24")


def product_scores(product: Path, sources: Path, tag: str) -> pd.DataFrame:
    events = pd.read_parquet(sources / "analysis" / f"generator_scores{tag}.parquet")
    events = events[events.variant == "generator_smooth"]
    pairs = pd.read_parquet(sources / "pairs.parquet").set_index("file_name")
    levels = pd.read_parquet(product / "levels.parquet")
    row = pd.Series(np.arange(len(levels)), index=levels.gtsm_index.to_numpy())
    row = row[~row.index.duplicated()]
    usable = ((levels.atlas == "fes2022") & (levels.level_source == "product")).to_numpy()
    info = pd.read_parquet(product / "hydrograph_info.parquet").set_index(["station", "rp"]).shape_source
    hydrographs = np.load(product / "hydrographs.npy", mmap_mode="r")
    rows = []
    for name in sorted(events.file_name.unique()):
        k = row.get(pairs.gtsm_index[name])
        if k is None or not usable[k]:
            continue
        for rp in TARGET_RPS:
            h = np.asarray(hydrographs[k, RPS.index(rp)], dtype=float)
            h = h[np.isfinite(h)]
            rows.append({"file_name": name, "rp": rp, "variant": "production", "station": levels.index[k],
                         "shape_source": info[(levels.index[k], rp)], **profile_measures(hourly_profile(h))})
    gauge = ["file_name", "rp", *(c for c in events.columns if c.startswith("gauge_"))]
    return pd.DataFrame(rows).merge(events[gauge], on=["file_name", "rp"])


def acceptance(scores: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Medians per spring-range class and RP, their ratio to the gauges' and whether the case passes."""
    s = scores.assign(range_class=pd.cut(scores.file_name.map(sites.gesla_harm__spring_range_m), RANGE_BINS))
    grouped = s.groupby(["range_class", "rp"], observed=True)
    table = pd.DataFrame({"n_sites": grouped.size()})
    for m in (*MEASURES, "ex090", "ex075"):
        table[m] = grouped[m].median()
        table[f"gauge_{m}"] = grouped[f"gauge_{m}"].median()
        table[f"{m}_ratio"] = table[m] / table[f"gauge_{m}"]
    table["passed"] = np.logical_and.reduce([(table[f"{m}_ratio"] - 1).abs() <= TOLERANCE for m in MEASURES])
    return table.reset_index()


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <study>/product_checks")
    parser.add_argument("--sources-dir", type=Path, default=None, help="default: <study>/level_sources")
    parser.add_argument("--tag", default="_1950", help="generator_validation.py run that holds the gauge events")
    args = parser.parse_args()
    args.sources_dir = args.sources_dir or study_dir() / "level_sources"
    args.out_dir = args.out_dir or study_dir() / "product_checks"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores = product_scores(args.product_dir, args.sources_dir, args.tag)
    scores.to_parquet(args.out_dir / "gauge_scores.parquet")
    sites = pd.read_csv(args.sources_dir / "analysis" / "levels_sites.csv", index_col=0)
    table = acceptance(scores, sites)
    table.to_csv(args.out_dir / "gauge_acceptance.csv", index=False, float_format="%.4g")
    print(f"{scores.file_name.nunique()} gauges, {int(table.passed.sum())} of {len(table)} cases pass")
    print(table[["range_class", "rp", "n_sites", *(f"{m}_ratio" for m in MEASURES), "ex090_ratio", "passed"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
