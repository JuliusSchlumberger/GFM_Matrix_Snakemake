"""Score a local-input scenario's merged flood map against its own FZ3-style benchmark.

Companion to rescore_england_fz3.py for a local-input scenario whose merged
waterdepth raster stays in its own native projected CRS (merge_england_local_tiles.py
- never reprojected onto the global EPSG:4326 chunk grid, docs/findings/local_input_validation.md). The benchmark
is a vector, so it is reprojected into that native CRS instead (cheap) rather than
reprojecting the raster (expensive) - validation.benchmark_fraction_from_vector and
.window_scoring_domain both take an explicit dst_crs for exactly this. Rows carry
validate_country.py's exposure columns (v.exposure_columns), population weights on the
native grid.

Defaults reproduce England's original behaviour exactly (bare --config call, no other
flags). --region picks which of the benchmark's named regions bounds the scoring window -
required whenever the benchmark has more than one (e.g. wales_nrw_floodzone_seas's
severn_estuary/menai_strait/wales); England's single-region benchmark doesn't need it.

Usage:
    python validation/rescore_floodzone3_local.py --config <england_local_input_materialized.yml>
    python validation/rescore_floodzone3_local.py --config <wales_local_input_materialized.yml> \\
        --benchmark-key wales_nrw_floodzone_seas --region severn_estuary
"""

import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, retry_transient_io  # noqa: E402
from merge import open_depth  # noqa: E402
from population_grid import population_per_pixel  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _scoring import _bbox_window, _iter_blocks, _local_scorer_args, _local_scoring  # noqa: E402


def _score_one_rp(rp, slr, cfg, scorer, native_crs, native_dir, benchmark_key, region_name) -> dict | None:
    exposure_threshold_m = float(cfg["exposure"]["exceedance_threshold_m"])
    population_path = scorer.gfm_catalog.get_source("population").path

    region = region_name if region_name is not None else next(iter(scorer.spec.regions))
    region_bbox_native = transform_bounds("EPSG:4326", native_crs, *scorer.spec.regions[region])

    raster_path = native_dir / f"waterdepth_{rp}_{slr}.vrt"
    tp = fp = fn = tn = 0.0
    model_wet_native_units = benchmark_wet_native_units = 0.0
    exposure_acc: dict[str, float] = defaultdict(float)
    n_processed = 0

    with open_depth(raster_path) as src:
        pixel_area_km2 = abs(src.transform.a * src.transform.e) / 1e6  # projected CRS: constant, metres
        window = _bbox_window(src, region_bbox_native)
        if window.width <= 0 or window.height <= 0:
            print(f"  {rp}: region bbox does not overlap the merged raster at all.")
            return None

        for _, _, depth, out_transform in _iter_blocks(src, window):
            block = scorer.score(depth, out_transform, src.nodata, native_crs)
            if block is None:
                continue
            n_processed += 1

            model_wet_native_units += float(block.model_wet.sum()) * pixel_area_km2
            benchmark_wet_native_units += float((block.fraction * block.not_water).sum()) * pixel_area_km2

            c_tp, c_fp, c_fn, c_tn = v.confusion_counts_soft(
                block.model_wet, block.fraction, block.domain_mask, pixel_area_km2,
            )
            tp += c_tp
            fp += c_fp
            fn += c_fn
            tn += c_tn

            exposure_wet = block.model_domain & (depth > exposure_threshold_m) & block.not_water
            people = population_per_pixel(population_path, depth.shape, out_transform, native_crs,
                                          open_raster=partial(retry_transient_io, rasterio.open))[0]
            for k, val in v.exposure_counts(block.model_wet, exposure_wet, block.fraction, block.domain_mask,
                                            pixel_area_km2, people).items():
                exposure_acc[k] += val
        print(f"  {rp}: {n_processed} block(s) with real model data.", flush=True)

    if n_processed == 0:
        return None
    metrics = v.metrics_from_counts(tp, fp, fn, tn)
    print(
        f"  {rp}: model_wet_km2={model_wet_native_units:.3f} benchmark_wet_km2={benchmark_wet_native_units:.3f}\n"
        f"  {rp}: HR={metrics['HR']:.3f} FAR={metrics['FAR']:.3f} CSI={metrics['CSI']:.3f} bias={metrics['bias']:.3f}"
    )
    return {
        "country": scorer.country_iso, "benchmark_key": benchmark_key, "return_period": rp,
        "waterlevel_name": slr, "region": region,
        "HR": metrics["HR"], "FAR": metrics["FAR"], "CSI": metrics["CSI"], "bias": metrics["bias"],
        "model_wet_km2": model_wet_native_units, "benchmark_wet_km2": benchmark_wet_native_units,
        **v.exposure_columns(exposure_acc),
    }


def main() -> None:
    args = _local_scorer_args(__doc__)
    cfg, scorer, native_dir, native_crs, return_periods = _local_scoring(args)
    val_cfg = cfg["validation"]
    slr = val_cfg["waterlevel_name"]

    rows = []
    for rp in return_periods:
        print(f"=== {rp} ===", flush=True)
        row = _score_one_rp(rp, slr, cfg, scorer, native_crs, native_dir, args.benchmark_key, args.region)
        if row is not None:
            rows.append(row)

    if not rows:
        print("No rows produced - nothing written.")
        return

    for row in rows:
        out_path = v.standalone_metrics_path(
            val_cfg["output_dir"], args.country, args.benchmark_key, row["return_period"], row["waterlevel_name"],
        )
        retry_transient_io(out_path.parent.mkdir, parents=True, exist_ok=True)
        atomic_write(out_path, lambda f, row=row: pd.DataFrame([row]).to_csv(f, index=False),
                     mode="w", encoding="utf-8", newline="")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
