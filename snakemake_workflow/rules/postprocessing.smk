"""Rules for merging per-tile flood results into spatial chunks, a VRT mosaic and plots.

Chunks (merge.chunk_size_deg) are merged independently so each job reads only
the tiles overlapping it.
"""

# chunk_id's constraint lives in common.smk: Snakemake merges all
# wildcard_constraints globally, so redeclaring here would shadow those.
_merge_chunk_waterdepth_path = os.path.join(
    config["postprocessing"]["merged_outputs"], "chunks",
    "waterdepth_{chunk_id}_{return_period}_{waterlevel_name}.tif",
)
_merge_chunk_outputs = {"waterdepth": _merge_chunk_waterdepth_path}
if config["postprocessing"]["write_provenance"]:
    # Per-cell winning tile_id (int16) of the max-combine; debugging handle.
    _merge_chunk_outputs["provenance"] = os.path.join(
        config["postprocessing"]["merged_outputs"], "chunks",
        "provenance_{chunk_id}_{return_period}_{waterlevel_name}.tif",
    )


rule merge_chunk:
    """Merge per-tile water depths within one chunk for one RP and SLR scenario.

    The fine waterdepth is not temp(): the VRT only references chunk files, and
    validation/validate_country.py and validation/run_multi_rp_summary.py read
    these files directly after the pipeline finishes.
    """
    input:
        waterdepth_tiles=waterdepth_tiles_for_chunk,
    output:
        **_merge_chunk_outputs,
    params:
        chunk_bounds=lambda wildcards: _chunk_bounds_dict[wildcards.chunk_id],
        pp_cfg=config["postprocessing"],
        raster_config=config["raster_format"],
    script:
        "../scripts/merge_chunk.py"


rule build_design_depth_chunk:
    """Build one chunk's 30 m design depth at one design SLR: each pixel at its geogunit's FLOPROS RP.

    Also writes the design floodplain (share of each exposure cell's land deeper than the threshold),
    from which retreat moves people. Design SLRs: protection.baseline_waterlevel_name and
    adaptation.slr_intensities.
    """
    input:
        waterdepth=lambda wildcards: expand(
            rules.merge_chunk.output.waterdepth,
            chunk_id=[wildcards.chunk_id], return_period=RETURN_PERIODS,
            waterlevel_name=[wildcards.waterlevel_name],
        ),
        population=lambda wildcards: expand(
            rules.prepare_exposure_grid_chunk.output.population, chunk_id=[wildcards.chunk_id])[0],
        geogunit=lambda wildcards: expand(
            rules.prepare_exposure_grid_chunk.output.geogunit, chunk_id=[wildcards.chunk_id])[0],
        land_mask=lambda wildcards: expand(
            rules.prepare_exposure_grid_chunk.output.land_mask, chunk_id=[wildcards.chunk_id])[0],
    output:
        design_depth=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "design",
            "design_waterdepth_{chunk_id}_{waterlevel_name}.tif",
        ),
        floodplain=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "design",
            "design_floodplain_{chunk_id}_{waterlevel_name}.tif",
        ),
    params:
        return_periods=config["boundary_conditions"]["return_periods"],
        default_rp=config["protection"]["default_rp"],
        threshold_m=config["exposure"]["exceedance_threshold_m"],
        block_size=config["postprocessing"]["block_size"],
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        flopros_source="flopros_protection_standards",
    script:
        "../scripts/build_design_depth_chunk.py"


def _exposure_fraction_inputs(waterdepth):
    """Inputs of an exposure-fraction rule whose event depth is `waterdepth` (an input function)."""
    return {
        "waterdepth": waterdepth,
        "design_depth": lambda wildcards: expand(
            rules.build_design_depth_chunk.output.design_depth,
            chunk_id=[wildcards.chunk_id], waterlevel_name=DESIGN_WATERLEVEL_NAMES,
        ),
        "land_mask": lambda wildcards: expand(
            rules.prepare_exposure_grid_chunk.output.land_mask, chunk_id=[wildcards.chunk_id])[0],
        "population": lambda wildcards: expand(
            rules.prepare_exposure_grid_chunk.output.population, chunk_id=[wildcards.chunk_id])[0],
    }


rule compute_exposure_fractions_chunk:
    """Pool one (chunk, RP, SLR) event's 30 m depth onto the exposure grid, per design SLR.

    Shares of each cell's land pixels: flooded, defence beaten (deeper than the design depth) and
    flooded outside the design floodplain. Replaces the fine waterdepth for exposure.
    """
    input:
        **_exposure_fraction_inputs(rules.merge_chunk.output.waterdepth),
    output:
        exposure_fractions=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "exposure_fractions",
            "exposure_fractions_{chunk_id}_{return_period}_{waterlevel_name}.tif",
        ),
    params:
        design_names=DESIGN_WATERLEVEL_NAMES,
        threshold_m=config["exposure"]["exceedance_threshold_m"],
        block_size=config["postprocessing"]["block_size"],
    script:
        "../scripts/compute_exposure_fractions_chunk.py"


rule merge_static_chunk:
    """Merge per-tile static (permanent) flood depths within one chunk for one SLR scenario."""
    input:
        waterdepth_tiles=static_tiles_for_chunk,
    output:
        waterdepth=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks",
            "static_waterdepth_{chunk_id}_{waterlevel_name}.tif",
        ),
    params:
        chunk_bounds=lambda wildcards: _chunk_bounds_dict[wildcards.chunk_id],
        pp_cfg=config["postprocessing"],
        raster_config=config["raster_format"],
    script:
        "../scripts/merge_chunk.py"


rule compute_static_exposure_fractions_chunk:
    """Pool one (chunk, SLR) static flood onto the exposure grid like an event: p = 1 of the EAI."""
    input:
        **_exposure_fraction_inputs(rules.merge_static_chunk.output.waterdepth),
    output:
        exposure_fractions=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "exposure_fractions",
            "static_exposure_fractions_{chunk_id}_{waterlevel_name}.tif",
        ),
    params:
        design_names=DESIGN_WATERLEVEL_NAMES,
        threshold_m=config["exposure"]["exceedance_threshold_m"],
        block_size=config["postprocessing"]["block_size"],
    script:
        "../scripts/compute_exposure_fractions_chunk.py"


rule build_mosaic_vrt:
    """Assemble all chunk outputs into a GDAL VRT mosaic for one RP and SLR scenario."""
    input:
        waterdepth=expand(
            rules.merge_chunk.output.waterdepth,
            chunk_id=CHUNK_IDS, allow_missing=True,
        ),
    output:
        waterdepth_vrt=os.path.join(
            config["postprocessing"]["merged_outputs"], "waterdepth_{return_period}_{waterlevel_name}.vrt",
        ),
    script:
        "../scripts/build_mosaic_vrt.py"


rule plot_merged_results:
    """Plot the VRT-mosaicked water-depth for one return period and SLR scenario."""
    input:
        waterdepth=rules.build_mosaic_vrt.output.waterdepth_vrt,
    output:
        waterdepth_plot=os.path.join(
            config["postprocessing"]["merged_outputs"], "plots",
            "waterdepth_{return_period}_{waterlevel_name}.png",
        ),
    params:
        pp_cfg=config["postprocessing"],
        threshold_m=config["exposure"]["exceedance_threshold_m"],
        deltadtm_mask=_data_catalog.get_source("deltadtm_mask").path,
        model_outputs=config["simulation"]["model_outputs"],
        tile_grid_path=config["tile_grid"]["path"],
    script:
        "../scripts/plot_merged_results.py"



rule prepare_exposure_grid_chunk:
    """Resolve and cache the population raster, geogunit IDs and land rasters once per chunk.

    Geogunit IDs are on population's grid (nearest-neighbour). The land mask (DeltaDTM: not ocean,
    lake or river) is on the merged depth grid, with its land pixels and area per population cell.
    All depend only on the chunk, so this avoids 100+ redundant fetches per chunk.
    """
    input:
        # Any (RP, SLR) works: only the chunk grid metadata is used.
        reference=lambda wildcards: expand(
            rules.merge_chunk.output.waterdepth,
            chunk_id=[wildcards.chunk_id],
            return_period=[RETURN_PERIODS[0]],
            waterlevel_name=[_PROTECTION_BASELINE_SLR],
        )[0],
    output:
        population=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks",
            "exposure_population_grid_{chunk_id}.tif",
        ),
        geogunit=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks",
            "exposure_geogunit_grid_{chunk_id}.tif",
        ),
        land_mask=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "land",
            "land_mask_{chunk_id}.tif",
        ),
        land_grid=os.path.join(
            config["postprocessing"]["merged_outputs"], "chunks", "land",
            "exposure_land_grid_{chunk_id}.tif",
        ),
    params:
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        # Catalog keys: data_catalog_gfm.yml holds dataset identifiers.
        population_source="population",
        geogunit_source="geogunit_protection_units",
        deltadtm_mask=_data_catalog.get_source("deltadtm_mask").path,
        block_size=config["postprocessing"]["block_size"],
    script:
        "../scripts/prepare_exposure_grid_chunk.py"
