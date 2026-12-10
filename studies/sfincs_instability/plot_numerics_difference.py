"""Quick-look of how local SFINCS variants change a tile's flood against its V0 run.

Per variant: the zsmax difference on cells wet in both, cells gained (black) and lost (orange).
Last panel: a zoom on the largest patch the zoom variant gains, with bed contours every 0.5 m.
Reads the run folders of local_numerics_test.py; writes <out-dir>/quicklook_<tile>_numerics.png
(default <study>/local_runs). Entry point `main()`, e.g.
``python plot_numerics_difference.py RP100/518 --models-dir <scratch>/models --variants V1a V1b``.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

from instability_paths import CONFIG, LOCAL_RUNS_DIR_NAME, REPO, parse_run, study_dir
from overshoot_maps import read_peak_map

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ZOOM_MARGIN_CELLS = 40
DZ_LIMIT_M = 0.1


def plot(tile_dir: Path, tile: str, scenario: str, variants: list[str], zoom: str, out: Path) -> None:
    a = read_peak_map(tile_dir / "V0" / "sfincs_map.nc")
    fig, axes = plt.subplots(1, len(variants) + 1, figsize=(5 * (len(variants) + 1), 5.5), constrained_layout=True)
    for ax, v in zip(axes[:-1], variants):
        b = read_peak_map(tile_dir / v / "sfincs_map.nc")
        gained, lost = b["wet"] & ~a["wet"], a["wet"] & ~b["wet"]
        dz = np.where(a["wet"] & b["wet"], b["zsmax"] - a["zsmax"], np.nan)
        im = ax.imshow(dz, origin="lower", cmap="RdBu_r", vmin=-DZ_LIMIT_M, vmax=DZ_LIMIT_M, interpolation="nearest")
        change = np.full(a["wet"].shape, np.nan)
        change[gained], change[lost] = 1, 0
        ax.imshow(change, origin="lower", cmap=ListedColormap(["orange", "black"]), vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(f"{tile} {scenario}: {v} - V0 zsmax (common wet)\nblack = gained ({int(gained.sum())}), "
                     f"orange = lost ({int(lost.sum())})", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.7, extend="both", label="zsmax difference (m)")
        if v != zoom:
            continue
        lab, n = ndimage.label(gained)
        if n == 0:
            axes[-1].set_title(f"{v} gains no cells", fontsize=9)
            continue
        sizes = np.bincount(lab.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        rr, cc = np.nonzero(lab == big)
        print(f"{v} gained cells: {n} patches, largest {sizes.max()} cells; top 5 sizes {sorted(sizes)[-5:]}")
        r0, r1 = max(rr.min() - ZOOM_MARGIN_CELLS, 0), rr.max() + ZOOM_MARGIN_CELLS
        c0, c1 = max(cc.min() - ZOOM_MARGIN_CELLS, 0), cc.max() + ZOOM_MARGIN_CELLS
        axes[-1].imshow(np.where(a["wet"], 0, np.nan)[r0:r1, c0:c1], origin="lower",
                        cmap=ListedColormap(["#9ecae1"]), interpolation="nearest")
        axes[-1].imshow(np.where(lab == big, 1, np.nan)[r0:r1, c0:c1], origin="lower", cmap=ListedColormap(["black"]),
                        interpolation="nearest")
        cs = axes[-1].contour(a["zb"][r0:r1, c0:c1], levels=np.arange(0, 6, 0.5), colors="grey", linewidths=0.5)
        axes[-1].clabel(cs, fontsize=6)
        nearby = np.nanmedian(a["zsmax"][max(rr.min() - 5, 0):rr.max() + 5, max(cc.min() - 5, 0):cc.max() + 5])
        axes[-1].set_title(f"zoom on largest gained patch: blue = V0 flood, black = gained in {v}\n"
                           f"bed contours 0.5 m; V0 zsmax nearby {nearby:.2f} m", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    git_hash = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    fig.suptitle(f"SFINCS local numerics test {scenario} tile {tile} (git {git_hash}): quick-look", fontsize=9)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", help="e.g. RP100/518")
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=["V1a", "V1b"])
    p.add_argument("--zoom", default="V1b", help="variant whose largest gained patch the last panel shows")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--out-dir", type=Path, help="default <study>/local_runs")
    args = p.parse_args()
    if args.zoom not in args.variants:
        raise SystemExit(f"--zoom {args.zoom} is not among --variants {args.variants}")
    scenario, tile = parse_run(args.run)
    out_dir = args.out_dir or study_dir(args.config) / LOCAL_RUNS_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    plot(args.models_dir / f"{scenario}_{tile}", tile, scenario, args.variants, args.zoom,
         out_dir / f"quicklook_{tile}_numerics.png")


if __name__ == "__main__":
    main()
