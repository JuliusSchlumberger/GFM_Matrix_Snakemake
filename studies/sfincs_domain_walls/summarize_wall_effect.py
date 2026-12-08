"""Pool wall_effect.py's tables: wall contact, the overlap pairs and the calibration under wall-aware masks.

Reads tile_summary.csv, tile_bins.csv and pair_bins.csv from --out-dir; writes wall_contact.csv,
pair_effect.csv, tile_effect.csv, selection_by_mask.csv and the quick-look wall_effect_quicklook.png
there. The tile bins carry no overlap weights: a place inside two tiles counts twice.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wall_effect import FSF_SWEEP, N_WALL, RATE_SWEEP, WALL_EDGES_KM  # noqa: E402

WALL_LABELS = [f"<{WALL_EDGES_KM[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(WALL_EDGES_KM[:-1], WALL_EDGES_KM[1:])] \
    + [f">={WALL_EDGES_KM[-1]:g}"]
PRODUCTION_RUN = "eikonal_landcover_fsf0.35"
SWEEPS = {"eikonal_landcover": [f"eikonal_landcover_fsf{v}" for v in FSF_SWEEP],
          "eikonal_uniform": [f"eikonal_uniform_rate{v}" for v in RATE_SWEEP]}
MASK_KM = (1.0, 2.0, 5.0, 10.0)
FAR_MIN_KM = 5.0  # the farther solve of a pair counts as the reference from this distance to its wall


def _bin_of(km: float) -> int:
    return int(np.digitize(km, WALL_EDGES_KM))


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b > 0 else np.nan


def _scores(g: pd.DataFrame) -> pd.Series:
    tp, fp, fn = g["matched_km2"].sum(), g["model_only_km2"].sum(), g["sfincs_only_km2"].sum()
    return pd.Series({"CSI": _div(tp, tp + fp + fn), "bias": _div(tp + fp, tp + fn),
                      "mean_err_m": _div(g["err_sum"].sum(), tp),
                      "rmse_m": np.sqrt(_div(g["sq_err_sum"].sum(), tp)),
                      "sfincs_mean_depth_m": _div(g["both_sfincs_depth_sum"].sum(), tp),
                      "sfincs_wet_km2": tp + fn, "scored_km2": g["scored_km2"].sum()})


def wall_contact(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the share of tiles with a wet land wall and the SFINCS flood near walls, pooled."""
    s = summary.copy()
    s["wet_wall_km"] = s[["wet_wall_land_km", "wet_wall_lake_km", "wet_wall_river_km"]].sum(axis=1)
    wet = s["sfincs_wet_km2"].sum()
    out = {"tiles": len(s), "tiles_with_wet_wall": int((s["wet_wall_km"] > 0).sum()),
           "tiles_wet_wall_ge_5km": int((s["wet_wall_km"] >= 5).sum()),
           "median_wet_wall_km_of_wet": float(s.loc[s["wet_wall_km"] > 0, "wet_wall_km"].median()),
           "median_p90_wall_depth_m_of_wet": float(s.loc[s["wet_wall_km"] > 0, "p90_wet_wall_depth_m"].median()),
           "sfincs_wet_km2": wet, "share_wet_in_wall_patches": s["sfincs_wet_reach_km2"].sum() / wet}
    for km in (1, 2, 5):
        out[f"share_wet_within_{km}km"] = s[f"sfincs_wet_within_{km}km_km2"].sum() / wet
    return pd.DataFrame([out])


def pair_effect(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per source and near-wall bin: nearer minus farther solve, the farther >= FAR_MIN_KM from its wall."""
    p = pairs[pairs["far_bin"] >= _bin_of(FAR_MIN_KM)]
    rows = []
    for (source, reach, nb), g in p.groupby(["source", "reach_near", "near_bin"]):
        both, n, f = g["both_km2"].sum(), g["near_only_km2"].sum(), g["far_only_km2"].sum()
        rows.append({"source": source, "reach_near": reach, "near_bin": nb, "near_km": WALL_LABELS[nb],
                     "area_km2": g["area_km2"].sum(), "union_km2": both + n + f,
                     "pair_csi": both / (both + n + f) if both + n + f else np.nan,
                     "extent_asym": (n - f) / (both + n + f) if both + n + f else np.nan,
                     "mean_diff_m": g["diff_sum"].sum() / both if both else np.nan,
                     "rms_diff_m": np.sqrt(g["sq_diff_sum"].sum() / both) if both else np.nan,
                     "far_mean_depth_m": g["far_depth_sum"].sum() / both if both else np.nan})
    return pd.DataFrame(rows)


def tile_effect(bins: pd.DataFrame, run: str = PRODUCTION_RUN) -> pd.DataFrame:
    """Per wall bin and wall reach: `run` against SFINCS, coast bins pooled."""
    g = bins[bins["run"] == run]
    out = g.groupby(["reach", "wall_bin"]).apply(_scores).reset_index()
    out["wall_km"] = [WALL_LABELS[b] for b in out["wall_bin"]]
    return out


def selection_by_mask(bins: pd.DataFrame) -> pd.DataFrame:
    """Per scoring mask: each sweep's area-CSI choice, its CSI, bias and depth errors, pooled."""
    masks = {"all": np.ones(len(bins), dtype=bool)}
    for km in MASK_KM:
        near = bins["wall_bin"] < _bin_of(km)
        masks[f"drop_wall_patches_<{km:g}km"] = ~(near & bins["reach"])
        masks[f"drop_all_<{km:g}km"] = ~near
    rows = []
    for name, keep in masks.items():
        b = bins[keep]
        for sweep, runs in SWEEPS.items():
            scores = pd.DataFrame({r: _scores(b[b["run"] == r]) for r in runs}).T
            if scores["CSI"].isna().all():
                continue
            best = scores["CSI"].idxmax()
            rows.append({"mask": name, "sweep": sweep, "selected": best, **scores.loc[best].to_dict(),
                         **{f"CSI@{r.rsplit('_', 1)[-1]}": scores.loc[r, "CSI"] for r in runs}})
        for r in ("eikonal_landcover_cap_fsf0.35", "bathtub_connected", "bathtub"):
            rows.append({"mask": name, "sweep": r, "selected": r, **_scores(b[b["run"] == r]).to_dict()})
    return pd.DataFrame(rows)


def quicklook(pair: pd.DataFrame, tile: pd.DataFrame, sel: pd.DataFrame, path: Path, label: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    x = np.arange(N_WALL)
    for source, ls in (("sfincs", "-"), (PRODUCTION_RUN, "--"), ("bathtub_connected", ":")):
        for reach, color in ((True, "C3"), (False, "C0")):
            d = pair[(pair["source"] == source) & (pair["reach_near"] == reach)].set_index("near_bin")
            d = d.reindex(x)
            axes[0, 0].plot(x, d["mean_diff_m"], ls, color=color, marker="o", ms=3,
                            label=f"{source}, {'wall patch' if reach else 'no wall patch'}")
            axes[0, 1].plot(x, d["extent_asym"], ls, color=color, marker="o", ms=3)
    axes[0, 0].set(ylabel="Depth, nearer minus farther solve (m)", ylim=(-0.3, 0.3))
    axes[0, 1].set(ylabel="Extent asymmetry (near-only - far-only) / union", ylim=(-0.3, 0.3))
    axes[0, 0].legend(fontsize=6, frameon=False)
    for reach, color in ((True, "C3"), (False, "C0")):
        d = tile[tile["reach"] == reach].set_index("wall_bin").reindex(x)
        axes[1, 0].plot(x, d["mean_err_m"], "-", color=color, marker="o", ms=3,
                        label=f"{PRODUCTION_RUN} - SFINCS, {'wall patch' if reach else 'no wall patch'}")
        axes[1, 0].plot(x, d["CSI"] - 1, "--", color=color, marker="s", ms=3, label=f"CSI - 1, {reach=}")
    axes[1, 0].set(ylabel="Depth error (m) / CSI - 1", ylim=(-1, 0.3))
    axes[1, 0].legend(fontsize=6, frameon=False)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xticks(x, WALL_LABELS, fontsize=7)
        ax.set_xlabel("Distance to the nearer solve's wall (km)" if ax is not axes[1, 0] else "Distance to wall (km)")
    lc = sel[sel["sweep"] == "eikonal_landcover"].set_index("mask")
    fsf = [float(v) for v in FSF_SWEEP]
    for i, (name, row) in enumerate(lc.iterrows()):
        if name == "all" or name.startswith("drop_wall_patches"):
            axes[1, 1].plot(fsf, [row[f"CSI@fsf{v}"] for v in FSF_SWEEP], marker="o", ms=3, label=name,
                            color=f"C{i % 10}")
    axes[1, 1].set(xlabel="friction_scale_factor", ylabel="Pooled area CSI (eikonal_landcover)")
    axes[1, 1].legend(fontsize=6, frameon=False)
    fig.suptitle(f"SFINCS domain walls, quick look - {label}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    d = args.out_dir
    bins = pd.read_csv(d / "tile_bins.csv")
    pairs = pd.read_csv(d / "pair_bins.csv")
    contact = wall_contact(pd.read_csv(d / "tile_summary.csv"))
    pair = pair_effect(pairs)
    tile = tile_effect(bins)
    sel = selection_by_mask(bins)
    for name, df in (("wall_contact", contact), ("pair_effect", pair), ("tile_effect", tile),
                     ("selection_by_mask", sel)):
        df.to_csv(d / f"{name}.csv", index=False)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent).stdout.strip()
    quicklook(pair, tile, sel, d / "wall_effect_quicklook.png", f"{d.name}, git {git}")
    print(f"wrote {d}")


if __name__ == "__main__":
    main()
