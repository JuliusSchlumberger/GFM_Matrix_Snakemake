"""Re-score England Flood Zone 3 (RP100/RP250 bracket) in bounded memory.

A narrower, memory-safe path than run_multi_rp_summary.py. Chunks are scored in
8192-px blocks because `benchmark_fraction_from_vector` rasterizes at
out_shape*supersample per side: a full 5deg chunk (~18,500 px) at supersample=5
needs a ~8.6 GB uint8 array. Rows carry validate_country.py's exposure columns
(v.exposure_columns).

Usage:
    python validation/rescore_england_fz3.py --config snakemake_workflow/config/config.yml
"""

import argparse
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, load_config, load_data_catalog, retry_transient_io  # noqa: E402
from merge import open_depth  # noqa: E402
from pipeline_plots import pixel_area_km2_grid  # noqa: E402
from population_grid import population_per_pixel  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _chunks import _chunks_overlapping_bbox  # noqa: E402
from _scoring import (  # noqa: E402
    _UK_ISO,
    AgreementMosaic,
    _BenchmarkScorer,
    _bbox_window,
    _iter_blocks,
    agreement_categories,
)
from plot_agreement_map import plot_standalone  # noqa: E402

_BENCHMARK_KEY = "england_ea_floodzone3_sea"
_RPS = ["RP100", "RP250"]


def _score_one_rp(rp, slr, cfg, scorer) -> dict | None:
    exposure_threshold_m = float(cfg["exposure"]["exceedance_threshold_m"])
    population_path = scorer.gfm_catalog.get_source("population").path

    region, region_bbox = next(iter(scorer.spec.regions.items()))
    chunk_paths = _chunks_overlapping_bbox(cfg, region_bbox, rp, slr)

    tp = fp = fn = tn = 0.0
    model_wet_km2 = benchmark_wet_km2 = 0.0
    exposure_acc: dict[str, float] = defaultdict(float)
    n_processed = 0
    val_cfg = cfg["validation"]
    mosaic = AgreementMosaic(region_bbox, float(val_cfg["plots"]["resolution_m"]))
    wet_fraction = float(val_cfg["benchmark_wet_fraction"])

    for chunk_path in chunk_paths:
        with open_depth(chunk_path) as src:
            chunk_window = _bbox_window(src, region_bbox)
            if chunk_window.width <= 0 or chunk_window.height <= 0:
                continue
            chunk_has_data = False

            for _, _, depth, out_transform in _iter_blocks(src, chunk_window):
                block = scorer.score(depth, out_transform, nodata=-9999.0)
                if block is None:
                    continue
                chunk_has_data = True

                area_km2 = pixel_area_km2_grid(out_transform, depth.shape[1], depth.shape[0])
                model_wet_km2 += float((block.model_wet * area_km2).sum())
                benchmark_wet_km2 += float((block.fraction * area_km2 * block.not_water).sum())

                c_tp, c_fp, c_fn, c_tn = v.confusion_counts_soft(
                    block.model_wet, block.fraction, block.domain_mask, area_km2,
                )
                tp += c_tp
                fp += c_fp
                fn += c_fn
                tn += c_tn
                mosaic.add(agreement_categories(block.model_wet, block.fraction, block.domain_mask, wet_fraction),
                           out_transform)

                for k, val in v.majority_counts(block.model_wet, block.fraction, block.domain_mask, area_km2).items():
                    exposure_acc[k] += val

                exposure_wet = block.model_domain & (depth > exposure_threshold_m) & block.not_water
                people = population_per_pixel(population_path, depth.shape, out_transform, "EPSG:4326",
                                              open_raster=partial(retry_transient_io, rasterio.open))[0]
                for k, val in v.exposure_counts(block.model_wet, exposure_wet, block.fraction, block.domain_mask,
                                                area_km2, people).items():
                    exposure_acc[k] += val

        if chunk_has_data:
            n_processed += 1
        print(f"    chunk {chunk_path.name}: done", flush=True)

    print(f"  {rp}: {n_processed}/{len(chunk_paths)} chunk(s) had real model data.")
    if n_processed == 0:
        return None
    metrics = v.metrics_from_counts(tp, fp, fn, tn)
    mosaic.write(v.standalone_agreement_path(val_cfg["output_dir"], _UK_ISO, _BENCHMARK_KEY, rp, slr))
    print(
        f"  {rp}: model_wet_km2={model_wet_km2:.1f} benchmark_wet_km2={benchmark_wet_km2:.1f}\n"
        f"  {rp}: HR={metrics['HR']:.3f} FAR={metrics['FAR']:.3f} CSI={metrics['CSI']:.3f} bias={metrics['bias']:.3f}"
    )
    return {
        "country": _UK_ISO, "benchmark_key": _BENCHMARK_KEY, "return_period": rp,
        "waterlevel_name": slr, "region": region,
        "HR": metrics["HR"], "FAR": metrics["FAR"], "CSI": metrics["CSI"], "EB": metrics["EB"],
        "bias": metrics["bias"], "model_wet_km2": model_wet_km2, "benchmark_wet_km2": benchmark_wet_km2,
        **v.majority_columns(exposure_acc),
        **v.exposure_columns(exposure_acc),
    }


def main() -> None:
    """Score FZ3 at RP100/RP250; write metrics_GBR_england_ea_floodzone3_sea_{RP}_{SLR}.csv per RP."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--figure", default=None,
                        help="agreement map PNG (default: validation.output_dir's GBR folder)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    val_cfg = cfg["validation"]
    slr = val_cfg["waterlevel_name"]

    gfm_catalog = load_data_catalog(cfg)
    bench_catalog = v.load_benchmark_catalog(val_cfg)

    spec = v.load_benchmark_spec(bench_catalog, _BENCHMARK_KEY)
    full_gdf = v.load_benchmark_4326(bench_catalog, spec)
    if full_gdf.empty:
        sys.exit(f"{_BENCHMARK_KEY}: empty after filtering - nothing to score.")
    scorer = _BenchmarkScorer(val_cfg, gfm_catalog, _UK_ISO, spec, full_gdf)

    rows = []
    for rp in _RPS:
        print(f"=== {rp} ===", flush=True)
        row = _score_one_rp(rp, slr, cfg, scorer)
        if row is not None:
            rows.append(row)

    if not rows:
        sys.exit("No rows produced - nothing written.")
    write_results(rows, val_cfg["output_dir"])
    plot_standalone(cfg, _UK_ISO, _BENCHMARK_KEY, {row["return_period"]: row for row in rows},
                    "England, EA Flood Zone 3 (sea, ~RP200)", Path(args.figure) if args.figure else None)


def write_results(rows: list[dict], output_dir: str | Path) -> list[Path]:
    """Write each RP's row to its own standalone metrics CSV (see validation.standalone_metrics_path)."""
    paths = []
    for row in rows:
        out_path = v.standalone_metrics_path(output_dir, _UK_ISO, _BENCHMARK_KEY, row["return_period"], row["waterlevel_name"])
        retry_transient_io(out_path.parent.mkdir, parents=True, exist_ok=True)
        atomic_write(out_path, lambda f, row=row: pd.DataFrame([row]).to_csv(f, index=False),
                     mode="w", encoding="utf-8", newline="")
        print(f"wrote {out_path}")
        paths.append(out_path)
    return paths


if __name__ == "__main__":
    main()
