"""Build the connectivity-first domain manifest (tile_grid.path).

Entry point: run(config), via `python run_preparation.py tile_generation`.
Stages are in src/connectivity_tiling.py; design in docs/methods_01 section 3.
Scenario-independent: depends only on the DeltaDTM mask, elevation and
tile_generation.elev_threshold_m. tile_id is assigned in hop_distance-ascending
run order. Phases 1, 3 and 5 (about 5 h in one process globally) run in
tile_generation.workers processes. Phase 3 checkpoints each component, with a
marker line even for zero-domain components so resume skips them; delete the
checkpoint to force a clean run.
"""

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config_utils import load_data_catalog, retry_transient_io  # noqa: E402
from connectivity_tiling import (  # noqa: E402
    ConnectivityConfig,
    Domain,
    assign_tile_id,
    bbox_to_polygon,
    build_connectivity_graph,
    compute_hop_distances,
    connected_components,
    load_raw_tile_index,
    merge_small_domains_tiered,
    overlapping_pairs,
    pad_hop0_domains_bbox,
    split_components,
    split_off_north_of,
)
from process_pool import available_cpus  # noqa: E402
from tiles import _scan_mask_dir, tiling_build_dir  # noqa: E402

from plot_domain_maps import plot_dropped_unreachable_map, plot_final_domains_map  # noqa: E402


def _write_gpkg(gdf: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    retry_transient_io(gdf.to_file, path, driver="GPKG")


def _domains_to_gdf(domains: list[Domain]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "split_reason": [d.split_reason for d in domains],
            "component_id": [d.component_id for d in domains],
            "approx_cells_M": [round(d.approx_native_cells / 1e6, 2) for d in domains],
        },
        geometry=[bbox_to_polygon(d.bbox) for d in domains],
        crs="EPSG:4326",
    )


def _load_checkpoint(checkpoint_path: Path) -> tuple[list[Domain], set[int]]:
    # done_ids includes zero-domain components via their "component_done" marker.
    if not checkpoint_path.exists():
        return [], set()
    domains: list[Domain] = []
    done_ids: set[int] = set()
    for line in checkpoint_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done_ids.add(rec["component_id"])
        if rec.get("marker") == "component_done":
            continue
        if "has_coast" not in rec:
            raise ValueError(f"{checkpoint_path} was written without coast flags: delete it to rebuild Phase 3")
        domains.append(Domain(
            bbox=tuple(rec["bbox"]), split_reason=rec["split_reason"],
            approx_native_cells=rec["approx_native_cells"], component_id=rec["component_id"],
            has_coast=rec["has_coast"],
        ))
    return domains, done_ids


def _append_checkpoint(checkpoint_path: Path, domains: list[Domain], component_id: int) -> None:
    with open(checkpoint_path, "a") as f:
        for d in domains:
            f.write(json.dumps({
                "bbox": list(d.bbox), "split_reason": d.split_reason,
                "approx_native_cells": d.approx_native_cells, "component_id": component_id, "has_coast": d.has_coast,
            }) + "\n")
        f.write(json.dumps({"marker": "component_done", "component_id": component_id}) + "\n")


def _write_size_histogram(final: gpd.GeoDataFrame, path: Path) -> None:
    """Plot native (1 arcsecond) pixel counts per domain, the solver's OOM-risk proxy."""
    n_cells = []
    for geom in final.geometry:
        minx, miny, maxx, maxy = geom.bounds
        width_arcsec = round((maxx - minx) * 3600)
        height_arcsec = round((maxy - miny) * 3600)
        n_cells.append(width_arcsec * height_arcsec)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(n_cells, bins=50, color="#3b6ea5", edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("Native (1 arcsecond) pixel count per domain")
    ax.set_ylabel("Number of domains (log scale)")
    ax.set_title(
        f"Final domain size distribution - n={len(final)} domains\n"
        f"min={min(n_cells):,}, median={int(np.median(n_cells)):,}, "
        f"mean={int(np.mean(n_cells)):,}, max={max(n_cells):,} px"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run(config: dict) -> None:
    """Build the connectivity-first domain manifest and write tile_grid.path.

    Also writes per-phase GeoPackages, a size histogram and methods maps to build/
    next to it. Phase 3 resumes from tile_generation_phase3_checkpoint.jsonl. Raises
    if two domains overlap: tiles only touch.
    """
    tg_cfg = config["tile_generation"]
    output_path = Path(config["tile_grid"]["path"])
    intermediate_dir = tiling_build_dir(output_path)

    def _write_intermediate(gdf: gpd.GeoDataFrame, filename: str) -> None:
        _write_gpkg(gdf, intermediate_dir / filename)

    catalog = load_data_catalog(config)
    mask_dir = Path(catalog["deltadtm_mask"].path).parent
    dem_dir = Path(catalog["deltadtm"].path).parent
    mask_index = _scan_mask_dir(mask_dir)
    dem_index = _scan_mask_dir(dem_dir)
    native_px_cache: dict[int, tuple[float, float]] = {}  # latitude row -> real DeltaDTM pixel size (deg)

    cfg = ConnectivityConfig(
        elev_threshold_m=tg_cfg["elev_threshold_m"],
        ocean_code=tg_cfg["ocean_code"],
        coarse_resolution_m=tg_cfg["coarse_resolution_m"],
        strip_resolution_m=tg_cfg["strip_resolution_m"],
        strip_width_deg=tg_cfg["strip_width_deg"],
        budget_cells=tg_cfg["budget_cells"],
        min_split_gap_coarse_cells=tg_cfg["min_split_gap_coarse_cells"],
        max_cut_aspect=tg_cfg["max_cut_aspect"],
        merge_trigger_cells=tg_cfg["merge_trigger_cells"],
        preferred_ceiling_cells=tg_cfg["preferred_ceiling_cells"],
        hard_ceiling_cells=tg_cfg["hard_ceiling_cells"],
        coastal_buffer_km=tg_cfg["coastal_buffer_km"],
    )

    print("Phase 0: load_raw_tile_index", flush=True)
    lat_min_deg, lat_max_deg = tg_cfg["lat_min_deg"], tg_cfg["lat_max_deg"]
    sub = load_raw_tile_index(mask_dir, lat_min_deg, lat_max_deg)
    print(f"  {len(sub)} raw DeltaDTM tiles within {lat_min_deg}..{lat_max_deg} deg latitude", flush=True)
    _write_intermediate(sub, "00_raw_tile_index.gpkg")

    workers = tg_cfg["workers"] or available_cpus()
    print(f"\nPhase 1: build_connectivity_graph ({workers} worker process(es) in Phases 1, 3 and 5)", flush=True)
    t0 = time.time()
    edges = build_connectivity_graph(sub, mask_index, dem_index, cfg, workers=workers)
    print(f"  {len(edges)} floodable-land connection(s), t={time.time() - t0:.0f}s", flush=True)

    clusters = connected_components(len(sub), edges)
    sizes = sorted(((len(members), root_idx) for root_idx, members in clusters.items()), reverse=True)
    print(f"Phase 2: {len(sizes)} connected component(s)", flush=True)

    intermediate_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = intermediate_dir / "tile_generation_phase3_checkpoint.jsonl"
    all_domains, done_ids = _load_checkpoint(checkpoint_path)
    if done_ids:
        print(f"Resuming Phase 3 - {len(done_ids)} component(s) already checkpointed in {checkpoint_path}", flush=True)

    n_total = len(sizes)
    todo = []
    for component_id, (_n_members, root_idx) in enumerate(sizes):
        if component_id not in done_ids:
            members = clusters[root_idx]
            todo.append((component_id, tuple(sub.loc[members, "geometry"].total_bounds),
                         set(sub.loc[members, "coord"])))
    t_phase3 = time.time()
    components = split_components(todo, mask_index, dem_index, cfg, set(sub["coord"]), native_px_cache, workers)
    for done, (component_id, pieces) in enumerate(components, 1):
        _append_checkpoint(checkpoint_path, pieces, component_id)
        all_domains.extend(pieces)
        print(
            f"  [{done}/{len(todo)}] component {component_id}: {sizes[component_id][0]} tile(s) -> "
            f"{len(pieces)} domain(s) (elapsed {(time.time() - t_phase3) / 60:.1f} min)",
            flush=True,
        )
    # Workers finish components in any order; every later phase takes them in component order.
    all_domains.sort(key=lambda d: d.component_id)

    print(f"\nPhase 3 complete: {len(all_domains)} domain(s) across {n_total} component(s), "
          f"t={time.time() - t_phase3:.0f}s", flush=True)
    _write_intermediate(_domains_to_gdf(all_domains), "01_domains_presplit.gpkg")

    merged = merge_small_domains_tiered(
        all_domains, cfg.merge_trigger_cells, cfg.preferred_ceiling_cells, cfg.hard_ceiling_cells,
        mask_index, native_px_cache=native_px_cache,
    )
    print(f"Phase 4 merge: {len(all_domains)} -> {len(merged)} domain(s)", flush=True)
    _write_intermediate(_domains_to_gdf(merged), "02_domains_merged.gpkg")

    north_deg = tg_cfg["drop_tiles_north_of_deg"]
    merged, north = split_off_north_of(merged, north_deg)
    print(f"Dropped {len(north)} domain(s) wholly north of {north_deg} deg", flush=True)
    if north:
        _write_intermediate(_domains_to_gdf(north), "02_dropped_north.gpkg")

    hop, unreachable = compute_hop_distances(merged, mask_index, cfg, Path(catalog["gebco"].path), workers=workers)
    n_hop0 = sum(1 for h in hop if h == 0)
    print(f"Phase 5 hop-distance: hop=0 {n_hop0}/{len(merged)}, unreachable (dropped) {len(unreachable)}", flush=True)
    unreachable_set = set(unreachable)
    if unreachable:
        _write_intermediate(_domains_to_gdf([merged[i] for i in unreachable]), "03_dropped_unreachable.gpkg")
    final_domains = [d for i, d in enumerate(merged) if i not in unreachable_set]
    final_hop = [h for i, h in enumerate(hop) if i not in unreachable_set]

    padded_domains = pad_hop0_domains_bbox(
        final_domains, final_hop, cfg.coastal_buffer_km,
        mask_index, native_px_cache=native_px_cache,
    )
    n_over = sum(1 for d in padded_domains if d.approx_native_cells > cfg.hard_ceiling_cells)
    if n_over:
        print(f"Phase 6 coastal pad: {n_over} hop=0 domain(s) exceed the hard ceiling once padded", flush=True)
    overlaps = overlapping_pairs(padded_domains)
    if overlaps:
        raise ValueError(f"{len(overlaps)} domain pair(s) overlap, e.g. {overlaps[:5]}: tiles must only touch")

    final_gdf = assign_tile_id(padded_domains, final_hop)
    retry_transient_io(final_gdf.to_file, output_path, driver="GPKG")
    print(f"\nWrote {len(final_gdf)} domains to {output_path}", flush=True)
    _write_intermediate(final_gdf, "04_tile_grid_final.gpkg")

    histogram_path = intermediate_dir / "tile_generation_final_size_histogram.png"
    _write_size_histogram(final_gdf, histogram_path)
    print(f"Wrote domain-size histogram -> {histogram_path}")
    print(f"Intermediate per-phase GeoPackages written to {intermediate_dir}")

    plot_final_domains_map(final_gdf, intermediate_dir)
    if unreachable:
        dropped_gdf = _domains_to_gdf([merged[i] for i in unreachable])
        plot_dropped_unreachable_map(dropped_gdf, intermediate_dir)


if __name__ == "__main__":
    sys.exit(
        "build_tile_manifest.py is not a standalone entry point.\n"
        "Run it via: python run_preparation.py tile_generation\n"
        "See run_preparation.py --help for the full list of steps."
    )
