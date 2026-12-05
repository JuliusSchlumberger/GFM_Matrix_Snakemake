"""Aggregate the per-tile calibration_result.json files into run tables and the selection.

Counts are on the 30 m subgrid over SFINCS-active land only; every metric is
pooled by summing counts across tiles first (flood_agreement.metrics_from_counts).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from calibration_paths import DEPTH_ACCURACY_NAME, SweepGrid, threaded_map
from flood_agreement import SFINCS_CLASS_LABELS, depth_error_metrics_from_pooled, diff_stats, metrics_from_counts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import retry_transient_io  # noqa: E402

RESULT_NAME = "calibration_result.json"
DISPLAY_LABEL = {
    "bathtub": "Bathtub",
    "bathtub_connected": "Connected bathtub",
    "bathtub_connected_cap": "Connected bathtub + volume cap",
    "straight_line": "Straight-line attenuation",
    "straight_line_cap": "Straight-line attenuation + volume cap",
    "eikonal_uniform": "Eikonal, uniform rate",
    "eikonal_landcover": "Eikonal, land-cover rate",
    "eikonal_uniform_cap": "Eikonal, uniform rate + volume cap",
    "eikonal_landcover_cap": "Eikonal, land-cover rate + volume cap",
}
COUNTS = ("matched_km2", "model_only_km2", "sfincs_only_km2")
COUNTS_POP = ("matched_pop", "model_only_pop", "sfincs_only_pop")  # people; absent in results without population
CV_BLOCK_DEG = 15.0  # side of the lon/lat blocks the blocked cross-validation keeps in one fold
CV_FOLDS = 5  # blocks are dealt into this many folds, so a fold holds out about 1 / CV_FOLDS of the tiles
CV_SEED = 0


def _read_result(path: Path) -> tuple[Path, dict | None]:
    try:
        # A missing file is not transient (tile not finished): skip it without retrying.
        if not path.exists():
            raise FileNotFoundError(path)
        return path, json.loads(retry_transient_io(path.read_text))
    except (OSError, ValueError):
        return path, None


def read_hists(path: Path, keep: Callable[[str], bool] = lambda name: True) -> dict[str, np.ndarray] | None:
    """Read the arrays of the .npz at `path` whose name passes `keep`, in file order; None if missing."""
    if not path.exists():
        return None
    with np.load(path) as hists:
        return {n: hists[n] for n in hists.files if keep(n)}


def load_results(base_dir: Path, tile_ids: list[str] | None = None) -> dict[int, dict]:
    """Load each tile's calibration_result.json, keyed by tile id.

    Reads are retried on transient share errors. Missing or unreadable files are
    skipped, and their count and tile ids are printed.
    """
    if tile_ids is None:
        paths = sorted(base_dir.glob(f"*/outputs/{RESULT_NAME}"))
    else:
        paths = [base_dir / str(t) / "outputs" / RESULT_NAME for t in tile_ids]
    out = {}
    skipped = []
    for p, d in threaded_map(_read_result, paths):
        if d is None:
            skipped.append(p.parent.parent.name)
            continue
        out[int(d["tile_id"])] = d
    if skipped:
        print(f"load_results: {len(skipped)} tile(s) without a readable {RESULT_NAME} skipped: "
              f"{', '.join(skipped)}", flush=True)
    return out


def run_label(key: str, results: dict[int, dict]) -> str:
    """Return a display label for run `key`: the variant's name and its parameter."""
    for r in results.values():
        e = (r.get("runs") or {}).get(key)
        if e:
            label = DISPLAY_LABEL[e["variant"]]
            extra = [f"{'fsf' if 'landcover' in e['variant'] else 'rate'} {e['parameter']:g}"] if e["parameter"] is not None else []
            return f"{label} ({', '.join(extra)})" if extra else label
    return key


def _check_one_wet_threshold(results: dict[int, dict]) -> None:
    tiles_by_threshold: dict = {}
    for tid, r in results.items():
        tiles_by_threshold.setdefault((r.get("settings") or {}).get("wet_threshold_m"), []).append(tid)
    if len(tiles_by_threshold) > 1:
        detail = "; ".join(f"{t} m: {len(ids)} tile(s), e.g. {sorted(ids)[:5]}" for t, ids in tiles_by_threshold.items())
        raise ValueError(f"tiles scored at different settings.wet_threshold_m cannot be pooled ({detail}): "
                         "rescore them (hpc/gfm_hpc.py sfincs post --rescore)")


def run_tables(results: dict[int, dict], grid: SweepGrid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_tile, pooled) run-vs-SFINCS extent tables.

    Areas in km2. Pooled rows sum counts across all tiles per run_key. Runs off `grid` (the
    calibration's sweep grid; others may be on disk from an earlier or larger grid) are left out.
    Raises ValueError when the tiles were scored at different wet thresholds.
    """
    _check_one_wet_threshold(results)
    rows = []
    for tid, r in results.items():
        for key, e in (r.get("runs") or {}).items():
            if not grid.contains(e["variant"], e["parameter"]):
                continue
            v = e["vs_sfincs"]
            rows.append({"tile_id": tid, "run_key": key, "variant": e["variant"],
                         "parameter": e["parameter"], **{c: v[c] for c in COUNTS},
                         **{c: v.get(c, np.nan) for c in COUNTS_POP},
                         **metrics_from_counts(*(v[c] for c in COUNTS))})
    per_tile = pd.DataFrame(rows)
    if per_tile.empty:
        return per_tile, per_tile
    per_tile = per_tile.sort_values(["variant", "run_key", "tile_id"]).reset_index(drop=True)
    pooled = []
    for key, g in per_tile.groupby("run_key"):
        first = g.iloc[0]
        pooled.append({"run_key": key, "variant": first.variant, "parameter": first.parameter, **_pooled_counts(g)})
    return per_tile, pd.DataFrame(pooled)


def _pooled_counts(g: pd.DataFrame) -> dict:
    s = g[list(COUNTS)].sum()
    p = g[list(COUNTS_POP)].sum(min_count=1)
    return {"n_tiles_scored": len(g), **s.to_dict(),
            **metrics_from_counts(s["matched_km2"], s["model_only_km2"], s["sfincs_only_km2"]),
            "n_tiles_pop": int(g[COUNTS_POP[0]].notna().sum()), **p.to_dict(),
            **{f"{m}_pop": val for m, val in metrics_from_counts(*p.to_numpy()).items()}}


def _sum_depth_hists(job: tuple[Path, list[tuple[int, dict]]]) -> tuple[dict, dict, dict]:
    # Reading a histogram file is CPU-bound (one header parse per array), so blocks of tiles go to
    # separate processes; each sums its block in tile order.
    base_dir, tiles = job
    acc, n_tiles, meta = {}, {}, {}
    for tid, runs in tiles:
        hists = read_hists(base_dir / str(tid) / "outputs" / DEPTH_ACCURACY_NAME,
                           lambda name: name.rsplit("__", 1)[0] in runs)
        if hists is None:
            continue
        for name, h in hists.items():
            key, weight = name.rsplit("__", 1)
            meta[key] = runs[key]
            acc[key, weight] = acc.get((key, weight), 0) + h
            if weight == "area":
                n_tiles[key] = n_tiles.get(key, 0) + 1
    return acc, n_tiles, meta


def depth_accuracy_table(base_dir: Path, results: dict[int, dict], grid: SweepGrid,
                         workers: int = 1) -> pd.DataFrame:
    """Pool every run's depth-difference histograms over the tiles; one row per denominator and class.

    Denominators: both_wet (cells both flood), reference_wet (every SFINCS-wet cell, a model-dry
    cell at its own sub-threshold depth), either_wet (every cell either floods; class "all"
    only). Weights: area (km2) and pop (people). Tiles without the histogram file and runs off
    `grid` are skipped.
    `workers` > 1 sums contiguous blocks of tiles in parallel and adds the blocks in order.
    """
    tiles = [(tid, {k: (e["variant"], e["parameter"]) for k, e in r["runs"].items() if grid.contains(e["variant"], e["parameter"])})
             for tid, r in results.items()]
    n_blocks = max(1, min(workers, len(tiles)))
    jobs = [(base_dir, [tiles[i] for i in idx]) for idx in np.array_split(np.arange(len(tiles)), n_blocks)]
    if n_blocks == 1:
        parts = [_sum_depth_hists(jobs[0])]
    else:
        with ProcessPoolExecutor(n_blocks) as ex:
            parts = list(ex.map(_sum_depth_hists, jobs))
    acc, n_tiles, meta = {}, {}, {}
    for part_acc, part_n, part_meta in parts:
        meta.update(part_meta)
        for k, h in part_acc.items():
            acc[k] = acc.get(k, 0) + h
        for k, n in part_n.items():
            n_tiles[k] = n_tiles.get(k, 0) + n
    rows = []
    for (key, weight), h in sorted(acc.items()):
        both, sfincs_only, model_only = h
        variant, parameter = meta[key]
        head = {"run_key": key, "variant": variant, "parameter": parameter,
                "n_tiles": n_tiles.get(key, 0), "weight": weight}
        for cells, by_class in (("both_wet", both), ("reference_wet", both + sfincs_only)):
            for label, hc in zip(SFINCS_CLASS_LABELS, by_class):
                rows.append({**head, "cells": cells, "sfincs_class_m": label, **diff_stats(hc)})
            rows.append({**head, "cells": cells, "sfincs_class_m": "all", **diff_stats(by_class.sum(axis=0))})
        rows.append({**head, "cells": "either_wet", "sfincs_class_m": "all", **diff_stats(h.sum(axis=(0, 1)))})
    return pd.DataFrame(rows)


SELECT_BY = ("CSI", "CSI_pop", "bias")
SCORE_METRICS = ("n_tiles_scored", "CSI", "bias", "HR", "FAR", "CSI_pop", "bias_pop")


def _selection_score(df: pd.DataFrame, select_by: str) -> pd.Series:
    # Higher is better.
    if select_by == "bias":
        return -(df["bias"] - 1.0).abs()
    return df[select_by]


def select_runs(pooled: pd.DataFrame, select_by: str = "CSI") -> dict:
    """Pick each variant's run over all tiles, and the best variant, by `select_by`.

    "CSI": highest pooled area CSI (propagation skill); "CSI_pop": highest pooled
    population-weighted CSI; "bias": |bias - 1| smallest. The same tiles select and score, so
    the scores are in-sample fits (blocked_cv gives the out-of-sample counterpart). Runs must
    cover the same tiles to compare (n_tiles_scored is reported).
    """
    if select_by not in SELECT_BY:
        raise ValueError(f"select_by must be one of {SELECT_BY}, got {select_by!r}")
    metrics = tuple(m for m in SCORE_METRICS if m in pooled.columns)
    out = {"select_by": select_by, "variants": {}}
    for variant, g in pooled.groupby("variant"):
        score = _selection_score(g, select_by)
        if score.isna().all():
            raise ValueError(f"no {select_by} for variant {variant}: cannot select its run")
        best = g.loc[score.idxmax()]
        out["variants"][variant] = {
            "run_key": best.run_key, "parameter": None if pd.isna(best.parameter) else float(best.parameter),
            "scores": {m: int(best[m]) if m == "n_tiles_scored" else float(best[m]) for m in metrics}}
    if out["variants"]:
        rows = pd.DataFrame({v: e["scores"] for v, e in out["variants"].items()}).T
        out["best_variant"] = _selection_score(rows.astype(float), select_by).idxmax()
    return out


BEST_PER_TILE_KEY = "best_per_tile"  # run_key suffix of a variant pooled at its best run per tile
CHOICE_COLUMNS = ("run_key", "variant", "parameter", "n_tiles_scored", *COUNTS, "HR", "FAR", "CSI", "bias",
                  "n_tiles_pop", *COUNTS_POP, "HR_pop", "FAR_pop", "CSI_pop", "bias_pop", "volume_cap_effect_CSI",
                  "MAE_m", "RMSE_m")


def best_runs(per_tile: pd.DataFrame, variant: str, global_key: str) -> pd.Series:
    """Return per tile (index tile_id) the run of `variant` with the highest area CSI.

    Ties, and tiles without a score, keep `global_key`. A run where neither it nor SFINCS floods
    agrees fully (CSI 1 instead of undefined).
    """
    runs = per_tile[per_tile["variant"] == variant]
    order = runs.drop_duplicates("run_key").sort_values("parameter")["run_key"].tolist()
    csi = runs.pivot(index="tile_id", columns="run_key", values="CSI").reindex(columns=order)
    union = runs.assign(union=runs[list(COUNTS)].sum(axis=1)).pivot(
        index="tile_id", columns="run_key", values="union").reindex(columns=order)
    score = csi.mask(union == 0, 1.0)
    filled = score.fillna(-1.0)
    keep = score.isna().all(axis=1)
    if global_key in filled:
        keep |= filled[global_key] >= filled.max(axis=1)
    return filled.idxmax(axis=1).where(~keep, global_key).rename("run_key")


def _class_mean(stats: list[dict], key: str) -> float:
    vals = [s[key] for s in stats if key in s]
    return float(np.mean(vals)) if vals else np.nan


def choice_tables(base_dir: Path, per_tile: pd.DataFrame, selection: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each variant pooled over all tiles at its selected run and at its best run per tile.

    One row per variant without volume cap, in DISPLAY_LABEL order (best_runs picks the run per tile),
    columns CHOICE_COLUMNS:
    the counts and scores of variant_runs_pooled.csv; volume_cap_effect_CSI, the pooled CSI of the
    variant's "_cap" twin, chosen the same way, minus its own; MAE_m and RMSE_m of model minus SFINCS
    depth on every SFINCS-wet cell, area-weighted, per SFINCS depth class from the chosen runs'
    histograms (DEPTH_ACCURACY_NAME), then averaged over the classes with equal weight.
    """
    rank = {v: i for i, v in enumerate(DISPLAY_LABEL)}
    entries = dict(sorted(selection["variants"].items(), key=lambda item: rank.get(item[0], len(rank))))
    tiles = pd.Index(np.sort(per_tile["tile_id"].unique()), name="tile_id")
    choices = {"global": {}, BEST_PER_TILE_KEY: {}}
    for v, e in entries.items():
        choices["global"][v] = pd.Series(e["run_key"], index=tiles, name="run_key")
        choices[BEST_PER_TILE_KEY][v] = (choices["global"][v] if e["parameter"] is None else
                                         best_runs(per_tile, v, e["run_key"]).reindex(tiles, fill_value=e["run_key"]))

    def read(tid: int) -> dict[str, np.ndarray]:
        wanted = {f"{c[v][tid]}__area" for c in choices.values() for v in entries}
        return read_hists(base_dir / str(tid) / "outputs" / DEPTH_ACCURACY_NAME, lambda name: name in wanted) or {}

    sums = {}
    for tid, hists in zip(tiles, threaded_map(read, tiles)):
        for case, c in choices.items():
            for v in entries:
                h = hists.get(f"{c[v][tid]}__area")
                if h is not None:
                    sums[case, v] = sums.get((case, v), 0) + h
    scored = per_tile.set_index(["tile_id", "run_key"])
    tables = {}
    for case, c in choices.items():
        pooled = {}
        for v, chosen in c.items():
            g = scored.reindex(pd.MultiIndex.from_arrays([chosen.index, chosen.to_numpy()])).dropna(subset=[COUNTS[0]])
            hist = sums.get((case, v))
            per_class = [diff_stats(h) for h in hist[0] + hist[1]] if hist is not None else []  # reference_wet
            best = case == BEST_PER_TILE_KEY and entries[v]["parameter"] is not None
            pooled[v] = {"run_key": f"{v}_{BEST_PER_TILE_KEY}" if best else entries[v]["run_key"], "variant": v,
                         "parameter": np.nan if case == BEST_PER_TILE_KEY else entries[v]["parameter"],
                         **_pooled_counts(g), "MAE_m": _class_mean(per_class, "mae_m"),
                         "RMSE_m": _class_mean(per_class, "rmse_m")}
        tables[case] = pd.DataFrame(
            [{**row, "volume_cap_effect_CSI": pooled[f"{v}_cap"]["CSI"] - row["CSI"] if f"{v}_cap" in pooled else np.nan}
             for v, row in pooled.items() if not v.endswith("_cap")], columns=list(CHOICE_COLUMNS))
    return tables["global"], tables[BEST_PER_TILE_KEY]


def cv_folds(meta: pd.DataFrame, block_deg: float = CV_BLOCK_DEG, n_folds: int = CV_FOLDS,
             seed: int = CV_SEED) -> pd.Series:
    """Return each tile's cross-validation fold: its `block_deg` lon/lat block, blocks dealt into `n_folds`.

    The blocks are shuffled (`seed`) and dealt round-robin, so every fold holds whole blocks
    from all over the globe.
    """
    lon = np.floor(meta["lon"].to_numpy() / block_deg).astype(int)
    lat = np.floor(meta["lat"].to_numpy() / block_deg).astype(int)
    blocks = np.array([f"{a}_{b}" for a, b in zip(lon, lat)])
    order = np.random.default_rng(seed).permutation(np.unique(blocks))
    fold = {b: i % n_folds for i, b in enumerate(order)}
    return pd.Series([fold[b] for b in blocks], index=meta["tile_id"].to_numpy(), name="fold")


def _pooled_scores(sums: pd.DataFrame) -> pd.DataFrame:
    # One row per run with summed COUNTS (and COUNTS_POP): add the metrics of run_tables' pooled rows.
    rows = []
    for r in sums.itertuples(index=False):
        d = r._asdict()
        m = metrics_from_counts(d["matched_km2"], d["model_only_km2"], d["sfincs_only_km2"])
        if all(c in d for c in COUNTS_POP):
            m.update({f"{k}_pop": v for k, v in metrics_from_counts(*(d[c] for c in COUNTS_POP)).items()})
        rows.append(m)
    return pd.concat([sums.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def blocked_cv(per_tile: pd.DataFrame, blocks: pd.Series, select_by: str = "CSI") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spatially blocked cross-validation: select each variant's run without a fold, score it on that fold.

    `blocks` maps tile_id to its fold (cv_folds). Whole spatial blocks keep overlapping and
    neighbouring tiles on one side of the split (Roberts et al., 2017, Ecography 40, 913-929).
    Returns (folds, summary). folds: per variant and fold, the run selected on the other folds and
    the fold's counts at it. summary: per variant, the in-sample pooled CSI of the run selected on
    all tiles, the out-of-sample CSI pooled over the folds' held-out counts, and how often a fold
    selects the all-tile run. Tiles without a fold are left out.
    """
    t = per_tile.assign(block=per_tile["tile_id"].map(blocks)).dropna(subset=["block"])
    counts = [c for c in (*COUNTS, *COUNTS_POP) if c in t.columns]
    parameter = t.drop_duplicates("run_key").set_index("run_key")["parameter"]
    by_block = t.groupby(["variant", "run_key", "block"])[counts].sum()
    total = by_block.groupby(level=["variant", "run_key"]).sum()
    n_tiles = t.groupby(["variant", "block"])["tile_id"].nunique()
    in_sample = select_runs(_pooled_scores(total.reset_index().assign(
        parameter=lambda d: d["run_key"].map(parameter))), select_by)["variants"]
    folds = []
    for variant in total.index.get_level_values("variant").unique():
        runs = total.xs(variant, level="variant")
        held_all = by_block.xs(variant, level="variant")
        for block in held_all.index.get_level_values("block").unique():
            held = held_all.xs(block, level="block").reindex(runs.index, fill_value=0.0)
            train = _pooled_scores((runs - held).reset_index())
            best_key = train.loc[_selection_score(train, select_by).idxmax(), "run_key"]
            folds.append({"variant": variant, "fold": block, "run_key": best_key,
                          "parameter": parameter[best_key], "n_tiles": int(n_tiles.get((variant, block), 0)),
                          **held.loc[best_key].to_dict()})
    folds = pd.DataFrame(folds)
    rows = []
    for variant, f in folds.groupby("variant"):
        oos = _pooled_scores(f[counts].sum().to_frame().T).iloc[0]
        chosen = in_sample[variant]
        rows.append({"variant": variant, "n_folds": len(f), "n_tiles": int(f["n_tiles"].sum()),
                     "parameter_all_tiles": chosen["parameter"],
                     "share_folds_same_run": float(np.mean(f["run_key"] == chosen["run_key"])),
                     "parameter_min": f["parameter"].min(), "parameter_max": f["parameter"].max(),
                     **{f"{m}_in_sample": chosen["scores"].get(m, np.nan) for m in ("CSI", "CSI_pop")},
                     **{f"{m}_out_of_sample": float(oos[m]) for m in ("CSI", "CSI_pop") if m in oos}})
    return folds, pd.DataFrame(rows)


def tile_table(results: dict[int, dict], runs: dict[str, str], meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build one row per tile with the columns of each run in `runs` (prefix -> run key).

    Areas in km2, depths in m. `meta` (tile_selection_metadata.csv) adds lon/lat.
    """
    rows = []
    for tid, r in results.items():
        row = {"tile_id": tid, "land_km2": r["domain"]["land_km2"],
               "sfincs_active_land_km2": r["domain"]["sfincs_active_land_km2"],
               "sfincs_inactive_land_km2": r["domain"]["sfincs_inactive_land_km2"],
               "sfincs_km2": r["sfincs"]["flooded_km2"], "sfincs_depth_median_m": r["sfincs"]["depth"]["median_m"]}
        for prefix, key in runs.items():
            e = (r.get("runs") or {}).get(key)
            v = (e or {}).get("vs_sfincs") or {}
            row.update({f"{prefix}_km2": (e or {}).get("flooded_km2"),
                        f"{prefix}_depth_median_m": ((e or {}).get("depth") or {}).get("median_m"),
                        f"{prefix}_matched_km2": v.get("matched_km2"), f"{prefix}_only_km2": v.get("model_only_km2"),
                        f"{prefix}_sfincs_only_km2": v.get("sfincs_only_km2"), f"{prefix}_CSI": v.get("CSI")})
        rows.append(row)
    df = pd.DataFrame(rows)
    if meta is not None and len(df):
        df = df.merge(meta[["tile_id", "lon", "lat"]], on="tile_id", how="left")
    return df


def pooled_depth_joint(results: dict[int, dict], key: str) -> dict:
    """Sum all tiles' depth-joint statistics and histograms for run `key` vs SFINCS.

    Histograms are None if no tile had a depth_joint.
    """
    keys = ("n", "sum_x", "sum_y", "sum_x2", "sum_y2", "sum_xy")
    out = {k: 0.0 for k in keys}
    out["hist_fine"] = out["hist_category"] = None
    for r in results.values():
        e = (r.get("runs") or {}).get(key)
        joint = ((e or {}).get("vs_sfincs") or {}).get("depth_joint")
        if not joint:
            continue
        for k in keys:
            out[k] += joint[k]
        for h in ("hist_fine", "hist_category"):
            a = np.asarray(joint[h])
            out[h] = a if out[h] is None else out[h] + a
    return out


def metrics_overview(results: dict[int, dict], keys: list[str]) -> pd.DataFrame:
    """Build the pooled agreement table vs SFINCS for the runs `keys`."""
    df = tile_table(results, {f"r{i}": k for i, k in enumerate(keys)})
    rows = []
    for i, key in enumerate(keys):
        p = f"r{i}"
        sub = df.dropna(subset=[f"{p}_matched_km2"])
        m, o, s = (sub[f"{p}_{c}"].sum() for c in ("matched_km2", "only_km2", "sfincs_only_km2"))
        rows.append({"run": run_label(key, results), "run_key": key,
                     "n_tiles_pooled": len(sub), "total_km2": float(sub[f"{p}_km2"].sum()),
                     "sfincs_km2": float(sub["sfincs_km2"].sum()),
                     "matched_km2": float(m), "model_only_km2": float(o), "sfincs_only_km2": float(s),
                     **metrics_from_counts(m, o, s),
                     **depth_error_metrics_from_pooled(pooled_depth_joint(results, key))})
    return pd.DataFrame(rows)
