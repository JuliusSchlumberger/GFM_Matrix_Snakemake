"""Quick-look of calibration SFINCS runs whose peak water rises above their forcing.

Panels: zsmax over the whole grid with the cell of largest excess, the excess around it, and the
spike of each wet cell there (labels: overshoot_maps). Read-only on the RP test (<paths.root>/sfincs_rp_test)
or, with --base-dir-name, on <paths.root>/<name>;
writes <out-dir>/<scenario>_<tile>.png (default <study>/rp_test_scan/quicklook or <study>/<name>_scan/quicklook).
Entry point `main()`, e.g. ``python plot_overshoot_run.py RP100/839 RP500/119``.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

from instability_paths import CONFIG, REPO, SCAN_DIR_NAME, parse_run, run_dirs, study_dir, tile_model_dir
from overshoot_maps import OVER_LIMIT_M, excess_above, load_run

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HALF_WINDOW_KM = 12.0


def _git_hash() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def plot_run(run_dir: Path, scenario: str, tile: str, out_dir: Path, git_hash: str, label: str) -> Path:
    r = load_run(tile_model_dir(run_dir, tile))
    f_tile = float(r["peak"].max())
    excess = excess_above(r, f_tile)
    k = np.unravel_index(np.nanargmax(excess), excess.shape)
    x0, y0 = r["x"][k], r["y"][k]
    k1 = min(k[1] + 1, r["x"].shape[1] - 1)
    dx = float(np.hypot(r["x"][k[0], k1] - x0, r["y"][k[0], k1] - y0)) or 100.0
    h = int(HALF_WINDOW_KM * 1000 / dx)
    window = (slice(max(k[0] - h, 0), k[0] + h + 1), slice(max(k[1] - h, 0), k[1] + h + 1))
    zsmax = r["zsmax"][window]
    spike = zsmax - ndimage.generic_filter(zsmax, np.nanmedian, size=3, mode="constant", cval=np.nan)
    print(f"{scenario}/{tile}: forcing peak {r['peak'].min():.2f}-{f_tile:.2f} m; zsmax max "
          f"{np.nanmax(r['zsmax']):.2f} m; {int(np.nansum(excess > OVER_LIMIT_M))} cells > {OVER_LIMIT_M:g} m above; "
          f"highest excess {excess[k]:.2f} m at cell {k}; window: wet {int(np.isfinite(zsmax).sum())} cells, "
          f"|spike| max {np.nanmax(np.abs(spike)):.2f} m, 99th pct {np.nanquantile(np.abs(spike), 0.99):.3f} m")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    im0 = ax[0].imshow(r["zsmax"], origin="lower", cmap="viridis", vmin=0, vmax=max(f_tile + 0.6, 1))
    ax[0].plot(k[1], k[0], "r+", ms=14)
    ax[0].set_title("(a) zsmax (m), whole grid; + highest excess")
    plt.colorbar(im0, ax=ax[0], shrink=0.8)
    im1 = ax[1].imshow(excess[window], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1].set_title(f"(b) zsmax - forcing peak max {f_tile:.2f} m, +/-{HALF_WINDOW_KM:g} km")
    plt.colorbar(im1, ax=ax[1], shrink=0.8)
    im2 = ax[2].imshow(spike, origin="lower", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax[2].set_title("(c) spike: zsmax - median of 3x3 wet neighbours (m)")
    plt.colorbar(im2, ax=ax[2], shrink=0.8)
    fig.suptitle(f"SFINCS {label} {scenario} tile {tile} (git {git_hash}): quick-look, not a deliverable")
    fig.tight_layout()
    out = out_dir / f"{scenario}_{tile}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="e.g. RP100/839")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--base-dir-name", help="a calibration run under paths.root (default: the RP test)")
    p.add_argument("--out-dir", type=Path, help="default <study>/rp_test_scan/quicklook, or <study>/<name>_scan/quicklook")
    args = p.parse_args()
    scan_name = SCAN_DIR_NAME if args.base_dir_name is None else f"{args.base_dir_name}_scan"
    out_dir = args.out_dir or study_dir(args.config) / scan_name / "quicklook"
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs, git_hash = run_dirs(args.config, args.base_dir_name), _git_hash()
    label = args.base_dir_name or "rp_test"
    for run in args.runs:
        scenario, tile = parse_run(run)
        print(plot_run(dirs[scenario], scenario, tile, out_dir, git_hash, label))


if __name__ == "__main__":
    main()
