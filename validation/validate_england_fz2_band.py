"""Score England Flood Zone 2 against the model's incremental RP100-RP1000 band.

EA defines FZ2 (sea) as the incremental 0.1%-0.5% AEP band (1-in-1000 to
1-in-200; environment.data.gov.uk/support/faqs/778338325), not the cumulative
1-in-1000 extent. The model band is wet at RP1000 and not wet at RP100, the
nearest native RP below the ~RP200 inner edge.

Usage:
    python validation/validate_england_fz2_band.py --config snakemake_workflow/config/config.yml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, load_config, load_data_catalog, retry_transient_io  # noqa: E402
from pipeline_plots import pixel_area_km2_grid  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _chunks import _chunks_overlapping_bbox  # noqa: E402
from _scoring import _UK_ISO, _BenchmarkScorer, _read_band_window  # noqa: E402

_BENCHMARK_KEY = "england_ea_floodzone2_sea"
_RP_INNER = "RP100"
_RP_OUTER = "RP1000"


def main() -> None:
    """Score the FZ2 band and write metrics_GBR_england_ea_floodzone2_sea_RP100-RP1000_{SLR}.csv."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    val_cfg = cfg["validation"]
    slr = val_cfg["waterlevel_name"]
    pp_chunk_deg = float(cfg["postprocessing"]["chunk_size_deg"])
    merged_chunks_dir = Path(cfg["postprocessing"]["merged_outputs"]) / "chunks"

    gfm_catalog = load_data_catalog(cfg)
    bench_catalog = v.load_benchmark_catalog(val_cfg)

    spec = v.load_benchmark_spec(bench_catalog, _BENCHMARK_KEY)
    full_gdf = v.load_benchmark_4326(bench_catalog, spec)
    if full_gdf.empty:
        sys.exit(f"{_BENCHMARK_KEY}: empty after filtering - nothing to score.")
    scorer = _BenchmarkScorer(val_cfg, gfm_catalog, _UK_ISO, spec, full_gdf)

    region, region_bbox = next(iter(spec.regions.items()))
    print(f"{_BENCHMARK_KEY} / {region}: band = model({_RP_OUTER}) minus model({_RP_INNER})")

    outer_paths = _chunks_overlapping_bbox(region_bbox, pp_chunk_deg, merged_chunks_dir, _RP_OUTER, slr)

    tp = fp = fn = tn = 0.0
    model_band_km2 = benchmark_wet_km2 = 0.0
    n_processed = 0

    for outer_path in outer_paths:
        chunk_id = outer_path.name.split("_")[1]
        inner_path = merged_chunks_dir / f"waterdepth_{chunk_id}_{_RP_INNER}_{slr}.tif"
        if not inner_path.exists():
            print(f"  {chunk_id}: missing {_RP_INNER} chunk - skipped.")
            continue

        band = _read_band_window(outer_path, inner_path, region_bbox)
        if band is None:
            continue
        depth_outer, depth_inner, out_transform = band
        block = scorer.score_band(depth_outer, depth_inner, out_transform, nodata=-9999.0)
        if block is None:
            continue
        n_processed += 1

        area_km2 = pixel_area_km2_grid(out_transform, depth_outer.shape[1], depth_outer.shape[0])
        model_band_km2 += float((block.model_wet * area_km2).sum())
        benchmark_wet_km2 += float((block.fraction * area_km2 * block.not_water).sum())

        c_tp, c_fp, c_fn, c_tn = v.confusion_counts_soft(block.model_wet, block.fraction, block.domain_mask, area_km2)
        tp += c_tp
        fp += c_fp
        fn += c_fn
        tn += c_tn

    print(f"  {n_processed}/{len(outer_paths)} chunk(s) had real model data in both RPs.")
    metrics = v.metrics_from_counts(tp, fp, fn, tn)
    print(
        f"  model_band_km2={model_band_km2:.1f}  benchmark_wet_km2={benchmark_wet_km2:.1f}\n"
        f"  HR={metrics['HR']:.3f}  FAR={metrics['FAR']:.3f}  CSI={metrics['CSI']:.3f}  bias={metrics['bias']:.3f}"
    )

    row = {
        "benchmark_key": _BENCHMARK_KEY, "region": region,
        "band_inner_rp": _RP_INNER, "band_outer_rp": _RP_OUTER,
        "model_band_km2": model_band_km2, "benchmark_wet_km2": benchmark_wet_km2,
        "HR": metrics["HR"], "FAR": metrics["FAR"], "CSI": metrics["CSI"], "bias": metrics["bias"],
    }
    write_result(row, val_cfg["output_dir"], slr)


def write_result(row: dict, output_dir: str | Path, slr: str) -> Path:
    """Write the band row to its standalone metrics CSV; the RP part is "RP100-RP1000"."""
    out_path = v.standalone_metrics_path(output_dir, _UK_ISO, _BENCHMARK_KEY,
                                         f"{row['band_inner_rp']}-{row['band_outer_rp']}", slr)
    retry_transient_io(out_path.parent.mkdir, parents=True, exist_ok=True)
    atomic_write(out_path, lambda f: pd.DataFrame([row]).to_csv(f, index=False), mode="w", encoding="utf-8", newline="")
    print(f"  wrote {out_path}")
    return out_path


if __name__ == "__main__":
    main()
