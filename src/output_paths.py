"""Paths of the per-tile, merged-chunk and exposure-grid outputs for Python callers.

The Snakemake rules spell the same patterns out (protected); tests/output_paths_validation pins both.
`return_period` is the wildcard form ("RP100"), `waterlevel_name` e.g. "SLR_0". The static outputs
are an SLR scenario's permanent flood, p = 1 of the EAI.
"""

from __future__ import annotations

from pathlib import Path

# Event name of a tile's static flood in the HPC event lists ("static_<SLR>").
STATIC_EVENT = "static"


def tile_waterdepth(model_outputs: str | Path, tile_id: int | str, return_period: str, waterlevel_name: str) -> Path:
    """Return one tile's solved water depth for one (RP, SLR) event."""
    return Path(model_outputs) / str(tile_id) / "results" / f"waterdepth_{return_period}_{waterlevel_name}.tif"


def tile_static_waterdepth(model_outputs: str | Path, tile_id: int | str, waterlevel_name: str) -> Path:
    """Return one tile's static (permanent) flood depth for one SLR scenario."""
    return Path(model_outputs) / str(tile_id) / "results" / f"static_waterdepth_{waterlevel_name}.tif"


def tile_event_output(model_outputs: str | Path, tile_id: int | str, event: str, waterlevel_name: str) -> Path:
    """Return a tile's output for one event: a return period ("RP100") or STATIC_EVENT."""
    if event == STATIC_EVENT:
        return tile_static_waterdepth(model_outputs, tile_id, waterlevel_name)
    return tile_waterdepth(model_outputs, tile_id, event, waterlevel_name)


def tile_event_solve_output(model_outputs: str | Path, tile_id: int | str, event: str, waterlevel_name: str) -> Path:
    """Return a tile's first solve of one event, before its update from its same-hop partners."""
    final = tile_event_output(model_outputs, tile_id, event, waterlevel_name)
    return final.parent / "solve" / final.name


def merged_waterdepth(merged_outputs: str | Path, chunk_id: str, return_period: str, waterlevel_name: str) -> Path:
    """Return one chunk's merged water depth for one (RP, SLR) event."""
    return Path(merged_outputs) / "chunks" / f"waterdepth_{chunk_id}_{return_period}_{waterlevel_name}.tif"


def merged_static_waterdepth(merged_outputs: str | Path, chunk_id: str, waterlevel_name: str) -> Path:
    """Return one chunk's merged static flood depth for one SLR scenario."""
    return Path(merged_outputs) / "chunks" / f"static_waterdepth_{chunk_id}_{waterlevel_name}.tif"


def exposure_population_grid(merged_outputs: str | Path, chunk_id: str) -> Path:
    """Return one chunk's population raster (the exposure grid)."""
    return Path(merged_outputs) / "chunks" / f"exposure_population_grid_{chunk_id}.tif"


def exposure_geogunit_grid(merged_outputs: str | Path, chunk_id: str) -> Path:
    """Return one chunk's FLOPROS geogunit ids on the exposure grid."""
    return Path(merged_outputs) / "chunks" / f"exposure_geogunit_grid_{chunk_id}.tif"


def land_mask(merged_outputs: str | Path, chunk_id: str) -> Path:
    """Return one chunk's 30 m land mask on the merged depth grid."""
    return Path(merged_outputs) / "chunks" / "land" / f"land_mask_{chunk_id}.tif"


def exposure_land_grid(merged_outputs: str | Path, chunk_id: str) -> Path:
    """Return one chunk's land pixels and land area per exposure cell."""
    return Path(merged_outputs) / "chunks" / "land" / f"exposure_land_grid_{chunk_id}.tif"


def design_waterdepth(merged_outputs: str | Path, chunk_id: str, waterlevel_name: str) -> Path:
    """Return one chunk's 30 m design depth (each pixel at its design RP) at one design SLR."""
    return Path(merged_outputs) / "chunks" / "design" / f"design_waterdepth_{chunk_id}_{waterlevel_name}.tif"


def design_floodplain(merged_outputs: str | Path, chunk_id: str, waterlevel_name: str) -> Path:
    """Return one chunk's design floodplain share per exposure cell at one design SLR."""
    return Path(merged_outputs) / "chunks" / "design" / f"design_floodplain_{chunk_id}_{waterlevel_name}.tif"


def exposure_fractions_dir(merged_outputs: str | Path) -> Path:
    """Return the directory of the per-event exposure fractions."""
    return Path(merged_outputs) / "chunks" / "exposure_fractions"


def exposure_fractions(merged_outputs: str | Path, chunk_id: str, return_period: str, waterlevel_name: str) -> Path:
    """Return one chunk's exposure fractions per exposure cell for one (RP, SLR) event."""
    return exposure_fractions_dir(merged_outputs) / f"exposure_fractions_{chunk_id}_{return_period}_{waterlevel_name}.tif"


def static_exposure_fractions(merged_outputs: str | Path, chunk_id: str, waterlevel_name: str) -> Path:
    """Return one chunk's exposure fractions per exposure cell for one SLR scenario's static flood."""
    return exposure_fractions_dir(merged_outputs) / f"static_exposure_fractions_{chunk_id}_{waterlevel_name}.tif"
