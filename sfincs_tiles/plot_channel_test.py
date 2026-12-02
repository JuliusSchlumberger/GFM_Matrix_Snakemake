"""Quick-look maps of the channel test: SFINCS max depth of control and each other arm, and their difference.

One PNG per tile in <base>/quicklook (one row per arm compared with control), <base> the
run_channel_test.py output folder. Diagnostics only (fixed colour scales). Runs in the gfm env.

Usage:
    python plot_channel_test.py --base .cleanup_baseline/channel_test --tiles 970 1005 --arms control carved
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

MAX_SIDE_PX = 1000
DEPTH_MAX_M = 3.0
DIFF_MAX_M = 1.0


def read_depth(path: Path, max_side_px: int = MAX_SIDE_PX) -> np.ndarray:
    """Read hmax_subgrid.tif decimated to at most `max_side_px` per side; NaN where dry."""
    with rasterio.open(path) as src:
        step = max(1, int(np.ceil(max(src.shape) / max_side_px)))
        out_shape = (int(np.ceil(src.height / step)), int(np.ceil(src.width / step)))
        depth = src.read(1, out_shape=out_shape, resampling=Resampling.nearest, masked=True)
    return depth.filled(np.nan).astype(np.float32)


def depth_difference(control: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Return test minus control (m), dry counted as 0 m; NaN where both are dry."""
    if control.shape != test.shape:
        raise ValueError(f"arms are on different grids: {control.shape} vs {test.shape}")
    both_dry = np.isnan(control) & np.isnan(test)
    return np.where(both_dry, np.nan, np.nan_to_num(test) - np.nan_to_num(control))


def plot_tile(tile_id: str, base: Path, out_dir: Path, git_hash: str,
              arms: tuple[str, ...] = ("control", "msl_wet")) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(arms) < 2 or arms[0] != "control":
        raise ValueError(f"arms must start with control and name at least one other arm, not {arms}")
    depth = {arm: read_depth(base / arm / tile_id / "sfincs_model" / "hmax_subgrid.tif") for arm in arms}
    fig, axes = plt.subplots(len(arms) - 1, 3, figsize=(15, 5 * (len(arms) - 1)), constrained_layout=True,
                             squeeze=False)
    for row, arm in zip(axes, arms[1:]):
        for ax, arr, title, cmap, vmin, vmax in (
            (row[0], depth["control"], "control", "Blues", 0.0, DEPTH_MAX_M),
            (row[1], depth[arm], arm, "Blues", 0.0, DEPTH_MAX_M),
            (row[2], depth_difference(depth["control"], depth[arm]), f"{arm} - control", "PuOr", -DIFF_MAX_M,
             DIFF_MAX_M),
        ):
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(title)
            ax.set_axis_off()
            fig.colorbar(im, ax=ax, shrink=0.7, extend="max" if vmin == 0.0 else "both",
                         label="Max depth (m)" if vmin == 0.0 else "Depth difference (m)")
    flooded_px = ", ".join(f"{arm} {int(np.isfinite(depth[arm]).sum())}" for arm in arms)
    fig.suptitle(f"SFINCS channel test, tile {tile_id}, RP100 SLR 0, {git_hash} | flooded px (decimated) {flooded_px}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"channel_test_{tile_id}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="run_channel_test.py output folder")
    parser.add_argument("--tiles", nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=["control", "msl_wet"], help="control first, then the compared arms")
    args = parser.parse_args()

    base = args.base
    git_hash = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=False).stdout.strip() or "nogit"
    failed = []
    for t in args.tiles:
        try:
            print(f"wrote {plot_tile(t, base, base / 'quicklook', git_hash, tuple(args.arms))}")
        except (OSError, ValueError) as e:
            failed.append(t)
            print(f"tile {t}: {e}", file=sys.stderr)
    if failed:
        sys.exit(f"no quick-look for tile(s) {', '.join(failed)}")


if __name__ == "__main__":
    main()
