"""Block-wise scoring against a vector benchmark, shared by the standalone validation scripts."""

import argparse
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import rasterio.crs
import rasterio.transform
import rasterio.windows
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from scipy import ndimage
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, load_data_catalog, retry_transient_io, return_period_label  # noqa: E402
from merge import open_depth  # noqa: E402
import validation as v  # noqa: E402
from earth import KM_PER_DEG, M_PER_DEG  # noqa: E402

# Not postprocessing.block_size (2048, tuned for raster writes): per-block catalog reads make
# 2048 too slow. 8192 keeps benchmark_fraction_from_vector's supersampled array at ~1.7 GB.
_BLOCK_SIZE = 8192

# Agreement raster codes, ordered so Resampling.max gives priority over > under > agree > dry
# when coarsening.
_CAT_DRY = 0
_CAT_AGREE = 1
_CAT_UNDER = 2
_CAT_OVER = 3
_CAT_NODATA = 255

_UK_ISO = "GBR"  # England and Wales; a benchmark's geogunit_ids narrow the country mask
_FP_BUFFER_KM = 1.0


def _fp_buffer_mask(fraction: np.ndarray, out_transform: Affine, buffer_km: float, geographic: bool) -> np.ndarray:
    """Mark the cells within `buffer_km` of any benchmark-wet cell (fraction > 0).

    Geographic (EPSG:4326) pixels are sized at the block's centre latitude, a small
    approximation over the few km of latitude a block spans; projected pixels are metres.
    """
    bench_wet = fraction > 1e-9
    if not bench_wet.any():
        return np.zeros(fraction.shape, dtype=bool)
    if bench_wet.all():
        return np.ones(fraction.shape, dtype=bool)
    if geographic:
        lat_center = out_transform.f + (fraction.shape[0] / 2.0) * out_transform.e
        dy_km = abs(out_transform.e) * KM_PER_DEG
        dx_km = abs(np.cos(np.radians(lat_center)) * out_transform.a) * KM_PER_DEG
    else:
        dy_km = abs(out_transform.e) / 1000.0
        dx_km = abs(out_transform.a) / 1000.0
    dist_km = ndimage.distance_transform_edt(~bench_wet, sampling=(dy_km, dx_km))
    return dist_km <= buffer_km


def _confusion_buffered(model_wet, fraction, domain_mask, weight, out_transform, geographic: bool):
    """Return (tp, fp, fn, tn, fp_unbuffered); fp counts only near benchmark flooding.

    Near: within `_FP_BUFFER_KM`, the restriction of Bates et al. (2021) after Wing et al. (2017).
    """
    tp, fp_unbuffered, fn, tn = v.confusion_counts_soft(model_wet, fraction, domain_mask, weight)
    buf = _fp_buffer_mask(fraction, out_transform, _FP_BUFFER_KM, geographic)
    _, fp, _, _ = v.confusion_counts_soft(model_wet, fraction, domain_mask & buf, weight)
    return tp, fp, fn, tn, fp_unbuffered


def _bbox_window(src, bbox) -> rasterio.windows.Window:
    """Return the whole-pixel window of `src` over `bbox` (in `src`'s CRS), clipped to the raster."""
    window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
    window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
    return window.round_offsets().round_lengths()


def _read_band_window(outer_path: Path, inner_path: Path, bbox) -> tuple[np.ndarray, np.ndarray, Affine] | None:
    """Return (outer depth, inner depth, transform) over `bbox`; None if it overlaps under half a pixel.

    The inner chunk is read in the outer one's window: a chunk id has one grid at every RP.
    """
    with open_depth(outer_path) as src:
        window = _bbox_window(src, bbox)
        if window.width <= 0 or window.height <= 0:
            return None
        depth_outer = src.read(1, window=window)
        out_transform = src.window_transform(window)
    with open_depth(inner_path) as src:
        depth_inner = src.read(1, window=window)
    return depth_outer, depth_inner, out_transform


def _iter_blocks(src, window: rasterio.windows.Window) -> Iterator[tuple[int, int, np.ndarray, Affine]]:
    """Yield (row_off, col_off, depth, transform) per `_BLOCK_SIZE` block; offsets within `window`."""
    for row_off in range(0, window.height, _BLOCK_SIZE):
        bh = min(_BLOCK_SIZE, window.height - row_off)
        for col_off in range(0, window.width, _BLOCK_SIZE):
            bw = min(_BLOCK_SIZE, window.width - col_off)
            block_window = rasterio.windows.Window(window.col_off + col_off, window.row_off + row_off, bw, bh)
            yield row_off, col_off, src.read(1, window=block_window), src.window_transform(block_window)


@dataclass
class _Block:
    model_domain: np.ndarray
    fraction: np.ndarray
    not_water: np.ndarray  # in scope: not permanent water, inside the country
    domain_mask: np.ndarray  # model_domain & not_water
    model_wet: np.ndarray


def agreement_categories(model_wet: np.ndarray, fraction: np.ndarray, domain_mask: np.ndarray,
                         wet_fraction: float) -> np.ndarray:
    """Return per-cell hit/miss/false-alarm codes (_CAT_*) for display.

    A cell is benchmark-wet where the benchmark covers at least `wet_fraction` of it; scoring
    itself weights by the coverage fraction instead.
    """
    bench_wet = fraction >= wet_fraction
    cat = np.full(model_wet.shape, _CAT_DRY, dtype="uint8")
    cat[domain_mask & model_wet & bench_wet] = _CAT_AGREE
    cat[domain_mask & ~model_wet & bench_wet] = _CAT_UNDER
    cat[domain_mask & model_wet & ~bench_wet] = _CAT_OVER
    return cat


class AgreementMosaic:
    """Accumulate agreement blocks onto one coarse EPSG:4326 grid over a bbox.

    Coarse cells take the highest code inside them (false alarm > miss > hit > dry), which
    overstates disagreement; display only, metrics come from the native blocks.
    """

    def __init__(self, bbox: list[float], resolution_m: float) -> None:
        minx, miny, maxx, maxy = bbox
        res_deg = resolution_m / M_PER_DEG
        width = max(1, int(np.ceil((maxx - minx) / res_deg)))
        height = max(1, int(np.ceil((maxy - miny) / res_deg)))
        self.transform = Affine(res_deg, 0, minx, 0, -res_deg, maxy)
        self.data = np.zeros((height, width), dtype="uint8")

    def add(self, categories: np.ndarray, transform: Affine) -> None:
        piece = np.zeros_like(self.data)
        reproject(source=categories, destination=piece, src_transform=transform, src_crs="EPSG:4326",
                  dst_transform=self.transform, dst_crs="EPSG:4326", resampling=Resampling.max)
        np.maximum(self.data, piece, out=self.data)

    def write(self, path: Path) -> None:
        retry_transient_io(Path(path).parent.mkdir, parents=True, exist_ok=True)
        profile = {"driver": "GTiff", "dtype": "uint8", "count": 1, "nodata": _CAT_NODATA, "crs": "EPSG:4326",
                   "transform": self.transform, "width": self.data.shape[1], "height": self.data.shape[0],
                   "compress": "lzw"}
        with retry_transient_io(rasterio.open, path, "w", **profile) as dst:
            dst.write(self.data, 1)
        print(f"    agreement raster: {path}")


class _BenchmarkScorer:
    """Score depth blocks against one vector benchmark, on any grid."""

    def __init__(self, val_cfg: dict, gfm_catalog, country_iso: str, spec: v.BenchmarkSpec, gdf) -> None:
        self.val_cfg = val_cfg
        self.gfm_catalog = gfm_catalog
        self.country_iso = country_iso
        self.spec = spec
        self.gdf = gdf  # EPSG:4326 (validation.load_benchmark_4326)
        self.sindex = gdf.sindex
        self.iso_lookup = v.load_iso_lookup(gfm_catalog, val_cfg["iso_lookup_source"])
        self.primary_threshold_m = float(val_cfg["primary_threshold_m"])
        self.supersample = int(val_cfg["benchmark_supersample"])

    def score(self, depth: np.ndarray, out_transform: Affine, nodata: float, native_crs=None) -> _Block | None:
        """Return one depth block's scoring inputs, or None where it holds no model data.

        `native_crs` is the block's projected CRS, None on the EPSG:4326 chunk grid. The benchmark
        is rasterized onto the block's own grid; the catalog layers are read over the block's
        EPSG:4326 bounds (validation.window_scoring_domain).
        """
        model_domain = v.model_domain_mask(depth, nodata=nodata)
        if not model_domain.any():
            return None
        fraction, not_water, domain_mask = self._benchmark_and_domain(model_domain, out_transform, native_crs)
        model_wet = model_domain & (depth > self.primary_threshold_m) & not_water
        return _Block(model_domain, fraction, not_water, domain_mask, model_wet)

    def score_band(
        self, depth_outer: np.ndarray, depth_inner: np.ndarray, out_transform: Affine, nodata: float,
    ) -> _Block | None:
        """Return the scoring inputs of the band wet in `depth_outer` but not in `depth_inner`.

        Both depths are one EPSG:4326 window of two return periods' merges; the model domain is
        where both hold data.
        """
        model_domain = v.model_domain_mask(depth_outer, nodata=nodata) & v.model_domain_mask(depth_inner, nodata=nodata)
        if not model_domain.any():
            return None
        fraction, not_water, domain_mask = self._benchmark_and_domain(model_domain, out_transform, None)
        wet_outer = model_domain & (depth_outer > self.primary_threshold_m) & not_water
        wet_inner = model_domain & (depth_inner > self.primary_threshold_m) & not_water
        return _Block(model_domain, fraction, not_water, domain_mask, wet_outer & ~wet_inner)

    def _benchmark_and_domain(
        self, model_domain: np.ndarray, out_transform: Affine, native_crs,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bbox_4326 = list(rasterio.transform.array_bounds(model_domain.shape[0], model_domain.shape[1], out_transform))
        dst_crs = "EPSG:4326"
        if native_crs is not None:
            bbox_4326 = list(transform_bounds(native_crs, "EPSG:4326", *bbox_4326))
            dst_crs = native_crs
        candidate_idx = list(self.sindex.query(box(*bbox_4326), predicate="intersects"))
        fraction = v.benchmark_fraction_from_vector(
            self.gdf.iloc[candidate_idx], out_transform, dst_crs, model_domain.shape, supersample=self.supersample,
        )
        not_water, domain_mask = v.window_scoring_domain(
            self.gfm_catalog, self.val_cfg["permanent_water_source"], self.val_cfg["permanent_water_codes"],
            self.val_cfg["geogunit_source"], self.iso_lookup, self.country_iso, bbox_4326, out_transform,
            model_domain, geogunit_ids=self.spec.geogunit_ids, dst_crs=dst_crs,
            benchmark_fraction=fraction if self.spec.score_beyond_border else None,
        )
        return fraction, not_water, domain_mask


def _add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --benchmark-key, --country and --region; the defaults score England's Flood Zone 3."""
    parser.add_argument("--benchmark-key", default="england_ea_floodzone3_sea")
    parser.add_argument("--country", default=_UK_ISO)
    parser.add_argument("--region", default=None,
                        help="named region bounding the scoring window - required if the "
                             "benchmark has more than one (e.g. wales_nrw_floodzone_seas)")


def _local_scorer_args(description: str) -> argparse.Namespace:
    """Parse the command line of a scorer of a local-input scenario's native-CRS merge."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    _add_benchmark_arguments(parser)
    return parser.parse_args()


def _local_scoring(args: argparse.Namespace) -> tuple[dict, _BenchmarkScorer, Path, rasterio.crs.CRS, list[str]]:
    """Return (config, scorer, local_native dir, its CRS, return periods) of a local-input scenario's scorer.

    The return periods ("RP100") are the scenario's boundary_conditions.return_periods; the CRS is the
    first one's merge's. Exits when the benchmark is empty after filtering.
    """
    cfg = load_config(args.config)
    val_cfg = cfg["validation"]
    slr = val_cfg["waterlevel_name"]

    gfm_catalog = load_data_catalog(cfg)
    bench_catalog = v.load_benchmark_catalog(val_cfg)

    spec = v.load_benchmark_spec(bench_catalog, args.benchmark_key)
    full_gdf = v.load_benchmark_4326(bench_catalog, spec)
    if full_gdf.empty:
        sys.exit(f"{args.benchmark_key}: empty after filtering - nothing to score.")

    return_periods = [return_period_label(rp) for rp in cfg["boundary_conditions"]["return_periods"]]
    native_dir = Path(cfg["postprocessing"]["merged_outputs"]) / "local_native"
    with retry_transient_io(rasterio.open, native_dir / f"waterdepth_{return_periods[0]}_{slr}.vrt") as probe:
        native_crs = probe.crs
    scorer = _BenchmarkScorer(val_cfg, gfm_catalog, args.country, spec, full_gdf)
    return cfg, scorer, native_dir, native_crs, return_periods
