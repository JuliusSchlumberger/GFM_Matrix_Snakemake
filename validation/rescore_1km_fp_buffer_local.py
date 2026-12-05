"""Side analysis: england_local_input's CSI under a 1 km false-positive buffer.

Native-CRS counterpart to rescore_1km_fp_buffer.py's England-FZ3 section (same
Bates et al. 2021 / Wing et al. 2017 restriction: false positives only count
within 1 km of the benchmark's own flood extent) for a local-input scenario
whose merged raster stays in its own native projected CRS (rescore_floodzone3_local.py
- never reprojected onto the global grid, docs/findings/local_input_validation.md). Simpler than the EPSG:4326
version's buffer-mask step: a projected CRS's pixel size is already in metres,
no per-block latitude correction needed.

Does NOT touch src/validation.py, src/merge.py or the production scorers - read-only,
ad-hoc, reuses their unmodified building blocks. Prints a before/after table; writes
nothing.

Defaults reproduce England's original behaviour exactly (bare --config call, no other
flags). --region picks which of the benchmark's named regions bounds the scoring window -
required whenever the benchmark has more than one (e.g. wales_nrw_floodzone_seas's
severn_estuary/menai_strait/wales); England's single-region benchmark doesn't need it.

Usage:
    python validation/rescore_1km_fp_buffer_local.py --config <england_local_input_materialized.yml>
    python validation/rescore_1km_fp_buffer_local.py --config <wales_local_input_materialized.yml> \\
        --benchmark-key wales_nrw_floodzone_seas --region severn_estuary
"""

import sys
from pathlib import Path

import pandas as pd
from rasterio.warp import transform_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merge import open_depth  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _scoring import _bbox_window, _confusion_buffered, _iter_blocks, _local_scorer_args, _local_scoring  # noqa: E402


def _score_one_rp(rp, slr, scorer, native_crs, native_dir, region_name) -> dict | None:
    region = region_name if region_name is not None else next(iter(scorer.spec.regions))
    region_bbox_native = transform_bounds("EPSG:4326", native_crs, *scorer.spec.regions[region])

    raster_path = native_dir / f"waterdepth_{rp}_{slr}.vrt"
    tp = fp = fp_unbuffered = fn = tn = 0.0
    n_processed = 0

    with open_depth(raster_path) as src:
        pixel_area_km2 = abs(src.transform.a * src.transform.e) / 1e6
        window = _bbox_window(src, region_bbox_native)
        if window.width <= 0 or window.height <= 0:
            return None

        for _, _, depth, out_transform in _iter_blocks(src, window):
            block = scorer.score(depth, out_transform, src.nodata, native_crs)
            if block is None:
                continue
            n_processed += 1
            c_tp, c_fp, c_fn, c_tn, c_fp_unbuf = _confusion_buffered(
                block.model_wet, block.fraction, block.domain_mask, pixel_area_km2, out_transform, geographic=False,
            )
            tp += c_tp
            fp += c_fp
            fp_unbuffered += c_fp_unbuf
            fn += c_fn
            tn += c_tn

    if n_processed == 0:
        return None
    baseline = v.metrics_from_counts(tp, fp_unbuffered, fn, tn)
    buffered = v.metrics_from_counts(tp, fp, fn, tn)
    return {
        "return_period": rp, "waterlevel_name": slr,
        "HR": buffered["HR"],  # fp-independent
        "FAR_baseline": baseline["FAR"], "FAR_1km_fp_buffer": buffered["FAR"],
        "CSI_baseline": baseline["CSI"], "CSI_1km_fp_buffer": buffered["CSI"],
        "bias_baseline": baseline["bias"], "bias_1km_fp_buffer": buffered["bias"],
    }


def main() -> None:
    args = _local_scorer_args(__doc__)
    cfg, scorer, native_dir, native_crs, return_periods = _local_scoring(args)
    slr = cfg["validation"]["waterlevel_name"]

    rows = []
    for rp in return_periods:
        print(f"=== {rp} ===", flush=True)
        row = _score_one_rp(rp, slr, scorer, native_crs, native_dir, args.region)
        if row is not None:
            rows.append(row)
            print(f"  {row}")

    if not rows:
        print("No rows produced.")
        return
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
