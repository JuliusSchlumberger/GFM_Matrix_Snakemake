"""Quick-look of peak water above the forcing peak per local SFINCS variant, zoomed on over-limit cells.

One row per tile, one column per variant; bed contours every 5 m mark cliffs and pits. Reads the run
folders of local_numerics_test.py; writes <out-dir>/quicklook_variant_overshoot.png. Entry point
`main()`, e.g. ``python plot_variant_overshoot.py RP100/1117 RP100/1034 --models-dir <scratch>/models``.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

from instability_paths import CONFIG, LOCAL_RUNS_DIR_NAME, REPO, parse_run, study_dir
from overshoot_maps import OVER_LIMIT_M, excess_above, load_run, over_limit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MARGIN_CELLS = 15
EXCESS_LIMIT_M = 1.5


def plot(models_dir: Path, runs: list[str], variants: list[str], out: Path) -> None:
    fig, axes = plt.subplots(len(runs), len(variants), figsize=(4.2 * len(variants), 3.8 * len(runs)),
                             constrained_layout=True, squeeze=False)
    for row, run in zip(axes, runs):
        scenario, tile = parse_run(run)
        loaded = {v: load_run(models_dir / f"{scenario}_{tile}" / v) for v in variants}
        peak = float(loaded[variants[0]]["peak"].max())
        excess = {v: excess_above(r, peak) for v, r in loaded.items()}
        flat = np.concatenate([over_limit(e) for e in excess.values()])
        if not flat.size:
            flat = np.array([int(np.nanargmax(excess[variants[0]]))])
        rr, cc = np.unravel_index(flat, loaded[variants[0]]["zb"].shape)
        r0, r1 = max(rr.min() - MARGIN_CELLS, 0), rr.max() + MARGIN_CELLS + 1
        c0, c1 = max(cc.min() - MARGIN_CELLS, 0), cc.max() + MARGIN_CELLS + 1
        zb = loaded[variants[0]]["zb"][r0:r1, c0:c1]
        for ax, v in zip(row, variants):
            e = excess[v]
            im = ax.imshow(e[r0:r1, c0:c1], origin="lower", cmap="RdBu_r", vmin=-EXCESS_LIMIT_M, vmax=EXCESS_LIMIT_M,
                           interpolation="nearest")
            ax.contour(zb, levels=np.arange(-20, 60, 5), colors="grey", linewidths=0.5)
            n_over = int((e > OVER_LIMIT_M).sum())
            ax.set_title(f"{tile} {scenario} {v}: {n_over} cells > {OVER_LIMIT_M} m, max {np.nanmax(e):.2f} m", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=row[-1], shrink=0.8, extend="both", label=f"zsmax - forcing peak {peak:.2f} m (m)")
    git_hash = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    fig.suptitle(f"SFINCS local variants, excess above the forcing peak; bed contours 5 m (git {git_hash}): quick-look",
                 fontsize=9)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="e.g. RP100/1117")
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=["V0", "V1b"])
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--out-dir", type=Path, help="default <study>/local_runs")
    args = p.parse_args()
    out_dir = args.out_dir or study_dir(args.config) / LOCAL_RUNS_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    plot(args.models_dir, args.runs, args.variants, out_dir / "quicklook_variant_overshoot.png")


if __name__ == "__main__":
    main()
