"""Aggregate the per-tile calibration_result.json files into run tables and the selection.

Counts are on the 30 m subgrid over SFINCS-active land only; every metric is pooled by summing
across tiles first: the extent counts (flood_agreement.metrics_from_counts) and the per-cell depth
error sums (flood_agreement.depth_errors).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from calibration_paths import SweepGrid, threaded_map
from flood_agreement import DEPTH_ERROR_METRICS, depth_errors, metrics_from_counts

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
# manuscript abbreviations of the variants without volume cap, and what they stand for
SHORT_LABEL = {"bathtub": "PB", "bathtub_connected": "CB", "straight_line": "SLAB", "eikonal_uniform": "UAB",
               "eikonal_landcover": "LAB"}
SHORT_LABEL_TEXT = {"bathtub": "plain bathtub", "bathtub_connected": "connectivity-corrected bathtub",
                    "straight_line": "straight-line attenuation-corrected bathtub",
                    "eikonal_uniform": "uniform attenuation-corrected bathtub",
                    "eikonal_landcover": "land-use-based attenuation-corrected bathtub"}
COUNTS = ("matched_km2", "model_only_km2", "sfincs_only_km2")
COUNTS_POP = ("matched_pop", "model_only_pop", "sfincs_only_pop")  # people; absent in results without population
DEPTH_WEIGHTS = {"area": "", "pop": "_pop"}  # depth_error weight -> suffix of its DEPTH_ERROR_METRICS columns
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
    """Return (per_tile, pooled) run-vs-SFINCS extent tables; per_tile also has each tile's depth errors.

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
                         **metrics_from_counts(*(v[c] for c in COUNTS)),
                         **depth_error_columns(v.get("depth_error") or {})})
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


def depth_error_columns(sums: dict[str, dict]) -> dict[str, float]:
    """Return the DEPTH_ERROR_METRICS per weight (area: no suffix, pop: _pop) from per-weight depth_error_sums.

    NaN for a weight without sums.
    """
    out = {}
    for weight, suffix in DEPTH_WEIGHTS.items():
        metrics = depth_errors(sums[weight]) if weight in sums else dict.fromkeys(DEPTH_ERROR_METRICS, np.nan)
        out.update({f"{name}{suffix}": value for name, value in metrics.items()})
    return out


def pooled_depth_errors(results: dict[int, dict], pairs: Iterable[tuple[int, str]]) -> dict[str, float]:
    """Pool the depth errors of (tile id, run key) pairs exactly: sum their per-cell sums, then the metrics.

    A pair whose result has no depth errors is left out (`tiles_without_depth_errors`). A sum some of
    the pairs lack (scored before it was added) is dropped, so its metric is NaN rather than partial.
    """
    total: dict[str, dict[str, float]] = {}
    seen: dict[str, int] = {}
    present: dict[str, dict[str, int]] = {}
    for tid, key in pairs:
        for weight, sums in (results[tid]["runs"][key]["vs_sfincs"].get("depth_error") or {}).items():
            seen[weight] = seen.get(weight, 0) + 1
            acc, n = total.setdefault(weight, {}), present.setdefault(weight, {})
            for name, value in sums.items():
                acc[name] = acc.get(name, 0.0) + value
                n[name] = n.get(name, 0) + 1
    complete = {w: {k: v for k, v in acc.items() if present[w][k] == seen[w]} for w, acc in total.items()}
    return depth_error_columns(complete)


def tiles_without_depth_errors(results: dict[int, dict]) -> list[int]:
    """Return the tiles with a run scored without depth errors; rescoring adds them."""
    return sorted(tid for tid, r in results.items()
                  if any("depth_error" not in e["vs_sfincs"] for e in (r.get("runs") or {}).values()))


def depth_accuracy_table(results: dict[int, dict], per_tile: pd.DataFrame) -> pd.DataFrame:
    """Pool each run's depth errors, model - SFINCS, over its tiles in `per_tile` (run_tables').

    MAE and RMSE (m) on the cells both flood, exact from the summed per-cell errors, area- and
    population-weighted (_pop). n_tiles counts the tiles with depth errors.
    """
    rows = []
    for key, g in per_tile.groupby("run_key"):
        pairs = [(t, key) for t in g["tile_id"] if "depth_error" in results[t]["runs"][key]["vs_sfincs"]]
        first = g.iloc[0]
        rows.append({"run_key": key, "variant": first.variant, "parameter": first.parameter,
                     "n_tiles": len(pairs), **pooled_depth_errors(results, pairs)})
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
                  *DEPTH_ERROR_METRICS, *(f"{m}_pop" for m in DEPTH_ERROR_METRICS))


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


def choice_tables(results: dict[int, dict], per_tile: pd.DataFrame,
                  selection: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each variant pooled over all tiles at its selected run and at its best run per tile.

    One row per variant without volume cap, in DISPLAY_LABEL order (best_runs picks the run per tile),
    columns CHOICE_COLUMNS:
    the counts and scores of variant_runs_pooled.csv; volume_cap_effect_CSI, the pooled CSI of the
    variant's "_cap" twin, chosen the same way, minus its own; MAE and RMSE of model minus SFINCS
    depth on the cells both flood, area- and population-weighted (pooled_depth_errors).
    """
    rank = {v: i for i, v in enumerate(DISPLAY_LABEL)}
    entries = dict(sorted(selection["variants"].items(), key=lambda item: rank.get(item[0], len(rank))))
    tiles = pd.Index(np.sort(per_tile["tile_id"].unique()), name="tile_id")
    choices = {"global": {}, BEST_PER_TILE_KEY: {}}
    for v, e in entries.items():
        choices["global"][v] = pd.Series(e["run_key"], index=tiles, name="run_key")
        choices[BEST_PER_TILE_KEY][v] = (choices["global"][v] if e["parameter"] is None else
                                         best_runs(per_tile, v, e["run_key"]).reindex(tiles, fill_value=e["run_key"]))
    scored = per_tile.set_index(["tile_id", "run_key"])
    tables = {}
    for case, c in choices.items():
        pooled = {}
        for v, chosen in c.items():
            g = scored.reindex(pd.MultiIndex.from_arrays([chosen.index, chosen.to_numpy()])).dropna(subset=[COUNTS[0]])
            best = case == BEST_PER_TILE_KEY and entries[v]["parameter"] is not None
            pooled[v] = {"run_key": f"{v}_{BEST_PER_TILE_KEY}" if best else entries[v]["run_key"], "variant": v,
                         "parameter": np.nan if case == BEST_PER_TILE_KEY else entries[v]["parameter"],
                         **_pooled_counts(g), **pooled_depth_errors(results, g.index)}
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


def metrics_overview(results: dict[int, dict], keys: list[str]) -> pd.DataFrame:
    """Build the pooled agreement table vs SFINCS for the runs `keys`: extent, and depth MAE / RMSE."""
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
                     **pooled_depth_errors(results, [(t, key) for t in sub["tile_id"]])})
    return pd.DataFrame(rows)
