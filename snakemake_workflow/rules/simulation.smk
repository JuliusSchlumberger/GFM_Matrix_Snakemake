"""Rules for running the eikonal flood model."""

_flooding = config["simulation"]["flooding"]


def _hydrograph_input(wildcards):
    # The volume cap's budget comes from the storm-tide hydrographs (no cap on the unconnected bathtub).
    capped = _flooding["volume_cap"]["enabled"] and _flooding["model"] != "bathtub"
    return [str(storm_tide_hydrograph_path(config))] if capped else []


def _static_level_input(wildcards):
    # Two-component propagation: the scenario and SLR_0 NetCDFs and the MDT station file
    # (boundaries.static_station_levels).
    if _flooding["slr_propagation"] != "two_component":
        return []
    s = static_level_inputs(config)
    names = sorted({wildcards.waterlevel_name, "SLR_0"})
    return [os.path.join(s["waterlevel_nc_dir"], s["nc_filename_template"].format(
        return_period=wildcards.return_period, waterlevel_name=n)) for n in names] + [s["mdt_path"]]


def _static_flood_input(wildcards):
    # The SLR fingerprint of run_static_inundation, read at the smallest return period.
    s = static_level_inputs(config)
    names = sorted({wildcards.waterlevel_name, "SLR_0"})
    return [os.path.join(s["waterlevel_nc_dir"], s["nc_filename_template"].format(
        return_period=RETURN_PERIODS[0], waterlevel_name=n)) for n in names] + [s["mdt_path"]]


def _neighbour_static_waterdepths(wildcards):
    return expand(rules.run_static_inundation.output.static_waterdepth,
                  tile_id=LOWER_HOP_NEIGHBOURS[int(wildcards.tile_id)], waterlevel_name=wildcards.waterlevel_name)


def _neighbour_waterdepths(wildcards):
    return expand(rules.run_eikonal.output.waterdepth, tile_id=LOWER_HOP_NEIGHBOURS[int(wildcards.tile_id)],
                  return_period=wildcards.return_period, waterlevel_name=wildcards.waterlevel_name)


rule run_eikonal:
    """Run the flood model for a single tile, return period and SLR scenario.

    `mem_mb` (eikonal_runner.estimate_eikonal_mem_mb) lets Snakemake throttle
    concurrency under `--resources mem_mb=<N>`; leave headroom (~80% of RAM).

    hop_distance == 0 tiles use station/IDW forcing (boundary_conditions.storm_tide_source); hop_distance >= 1 tiles
    are seeded from non-zero cells of strictly-lower-hop overlapping tiles for
    the SAME scenario. With no stations / no flooded seeds, an all-ZERO
    waterdepth is written ("definitely dry") and logged to
    `model_outputs/skipped_tiles/{tile_id}_{return_period}_{waterlevel_name}.txt`.

    On `MemoryError` the tile is marked in `model_outputs/oom_tiles/{tile_id}.txt` and the
    job fails without output; the tile's other scenarios then fail at once until the
    marker is removed (give the jobs more memory first).
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        boundaries=rules.extract_boundaries.output.boundaries,
        tile_grid=config["tile_grid"]["path"],  # hop_distance and the hop>=1 neighbours
        neighbour_waterdepths=_neighbour_waterdepths,  # a hop>=1 tile's seeds
        hydrograph=_hydrograph_input,
        static_level=_static_level_input,
    output:
        waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results",
            "waterdepth_{return_period}_{waterlevel_name}.tif",
        ),
    params:
        model_outputs=config["simulation"]["model_outputs"],
        # Neighbour dem/mask for hop>=1 are preprocessing inputs (shared per
        # calibration group), not results; defaults to model_outputs.
        preprocessing_inputs_dir=config["simulation"]["preprocessing_inputs_dir"] or config["simulation"]["model_outputs"],
        tile_grid_path=config["tile_grid"]["path"],
        # Same values as at tile-generation time (wet/dry classification).
        ocean_code=config["tile_generation"]["ocean_code"],
        n_scenarios_per_tile=len(RETURN_PERIODS) * len(WATERLEVEL_NAMES),
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
        hydrograph_path=str(storm_tide_hydrograph_path(config)),
    resources:
        # Deliberately generous; over-estimating only reduces concurrency.
        mem_mb=lambda wildcards, input: estimate_eikonal_mem_mb(
            input.dem,
            config["simulation"]["eikonal_mem_estimate"],
        ),
    script:
        "../scripts/run_eikonal.py"


rule run_static_inundation:
    """Write a tile's static flood depth for one SLR scenario: its permanent inundation (p = 1 of the EAI).

    The two-component solve without the storm tide (eikonal_runner.TileScenarioRunner.run_static): cells
    below MDT + 2020 offset + SLR fingerprint, connected to the coastline (hop 0) or to the lower-hop
    neighbours' static flood (hop >= 1), and under the eikonal the land their water flows on to.
    Zeros where a hop-0 tile has no stations.
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        boundaries=rules.extract_boundaries.output.boundaries,
        tile_grid=config["tile_grid"]["path"],
        neighbour_static_waterdepths=_neighbour_static_waterdepths,
        static_level=_static_flood_input,
    output:
        static_waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results",
            "static_waterdepth_{waterlevel_name}.tif",
        ),
    params:
        model_outputs=config["simulation"]["model_outputs"],
        preprocessing_inputs_dir=config["simulation"]["preprocessing_inputs_dir"] or config["simulation"]["model_outputs"],
        tile_grid_path=config["tile_grid"]["path"],
        ocean_code=config["tile_generation"]["ocean_code"],
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
        fingerprint_return_period=RETURN_PERIODS[0],
    script:
        "../scripts/run_static_inundation.py"
