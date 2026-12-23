"""Skew surges at example stations before and after the storm-tide product's QA steps (§8.4).

For each station: the hourly FES tide and GTSM residual around its largest skew surge, and the
ranked skew surges under (a) every local tide maximum as a high water, raw residual; (b) the
product's rules: low-water bumps dropped (`tide_statistics.high_waters`), despiked residual. Reads
the product
directory of `run_preparation.py storm_tide_product`; writes <out-dir>/qa_examples.npz for
the summary figure.

Usage:
    python studies/boundary_forcing/level_product_qa.py --product-dir <storm_tide_product_dir> [--out-dir <dir>] \
        [--config snakemake_workflow/config/config.yml]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config_utils import load_config  # noqa: E402
from logs import configure_logging  # noqa: E402
from gtsm_series import load_series, station_series  # noqa: E402
from skew_surge import despike, skew_surges  # noqa: E402
from tide_statistics import high_waters  # noqa: E402
from tide_prediction import fes2022_model, on_hourly_grid, predict, seasonal_columns  # noqa: E402

from study_paths import study_dir  # noqa: E402

EXAMPLES = {18406: "Ungava Bay (double low waters)", 13187: "Arafura coast, New Guinea (GTSM spikes)",
            15320: "Mississippi delta (hurricanes in the ETC record)"}
WINDOW_HR = 48
TOP_N = 300


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="output directory (default: <study>/product_checks)")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--override", default=None, help="YAML merged over the config")
    args = parser.parse_args()
    out = Path(args.product_dir)
    dest = Path(args.out_dir) if args.out_dir else study_dir(args.config) / "product_checks"
    cfg = load_config(args.config, args.override)
    cache = Path(cfg["storm_tide_product"]["cache_dir"])
    stations = pd.read_csv(out / "stations.csv", index_col="station")
    st_tab, time, series = load_series(cache / "gtsm_surge_stations")
    pos = dict(zip(st_tab.gtsm_index, range(len(st_tab))))
    hc = np.load(cache / "fes_constants.npz")["fes2022"]
    hc[:, seasonal_columns(fes2022_model(cache / "fes2022"))] = 0.0
    b_re = np.load(cache / "fes2022_hourly_re.npy", mmap_mode="r")
    b_im = np.load(cache / "fes2022_hourly_im.npy", mmap_mode="r")
    idx, _ = on_hourly_grid(time.to_numpy(), np.zeros(len(time)))
    result = {"stations": np.array(list(EXAMPLES)), "labels": np.array(list(EXAMPLES.values()))}
    for k in EXAMPLES:
        th = predict(b_re, b_im, hc[k])
        g = np.full(len(th), np.nan)
        g[idx] = station_series(series, pos[int(stations.gtsm_index[k])])
        hw = np.flatnonzero((th[1:-1] > th[:-2]) & (th[1:-1] >= th[2:])) + 1  # every local maximum
        h = th[hw]
        old = skew_surges(g + th, hw, h)
        hw_new = high_waters(th, 3600.0)
        h_new = th[hw_new]
        new = skew_surges(despike(g) + th, hw_new, h_new)
        top = hw[np.nanargmax(old)]
        win = slice(top - WINDOW_HR, top + WINDOW_HR + 1)
        result[f"{k}_tide"], result[f"{k}_residual"] = th[win], g[win]
        result[f"{k}_hw_old"] = hw[(hw >= win.start) & (hw < win.stop)] - top
        result[f"{k}_hw_new"] = hw_new[(hw_new >= win.start) & (hw_new < win.stop)] - top
        for name, s in (("old", old), ("new", new)):
            result[f"{k}_ranked_{name}"] = np.sort(s[np.isfinite(s)])[::-1][:TOP_N]
        print(f"{stations.station_id[k]}: largest skew surge {np.nanmax(old):.2f} -> {np.nanmax(new):.2f} m", flush=True)
    np.savez(dest / "qa_examples.npz", **result)


if __name__ == "__main__":
    main()
