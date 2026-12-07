"""Rules for running the flood model per tile event: a first solve, then one update from its partners."""

_flooding = config["simulation"]["flooding"]
_preprocessing_or_model_outputs = config["simulation"]["preprocessing_inputs_dir"] or config["simulation"]["model_outputs"]


def _hydrograph_input(wildcards):
    # The volume cap's budget comes from the storm-tide hydrographs; it bounds only a hop-0 tile's solve
    # from its coast (no cap on the unconnected bathtub).
    capped = (_flooding["volume_cap"]["enabled"] and _flooding["model"] != "bathtub"
              and HOP_DISTANCE[int(wildcards.tile_id)] == 0)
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
    # The SLR fingerprint of the static flood, read at the smallest return period.
    s = static_level_inputs(config)
    names = sorted({wildcards.waterlevel_name, "SLR_0"})
    return [os.path.join(s["waterlevel_nc_dir"], s["nc_filename_template"].format(
        return_period=RETURN_PERIODS[0], waterlevel_name=n)) for n in names] + [s["mdt_path"]]


def _lower_partner_waterdepths(wildcards):
    return expand(rules.run_eikonal.output.waterdepth, tile_id=LOWER_PARTNERS[int(wildcards.tile_id)],
                  return_period=wildcards.return_period, waterlevel_name=wildcards.waterlevel_name)


def _same_partner_solves(wildcards):
    return expand(rules.solve_eikonal.output.waterdepth, tile_id=SAME_PARTNERS[int(wildcards.tile_id)],
                  return_period=wildcards.return_period, waterlevel_name=wildcards.waterlevel_name)


def _lower_partner_static_waterdepths(wildcards):
    return expand(rules.run_static_inundation.output.static_waterdepth,
                  tile_id=LOWER_PARTNERS[int(wildcards.tile_id)], waterlevel_name=wildcards.waterlevel_name)


def _same_partner_static_solves(wildcards):
    return expand(rules.solve_static_inundation.output.static_waterdepth,
                  tile_id=SAME_PARTNERS[int(wildcards.tile_id)], waterlevel_name=wildcards.waterlevel_name)


def _eikonal_mem_mb(wildcards, input):
    # Deliberately generous; over-estimating only reduces concurrency.
    return estimate_eikonal_mem_mb(input.dem, config["simulation"]["eikonal_mem_estimate"])


rule solve_eikonal:
    """Solve a tile's flood for one return period and SLR scenario, before its partners' update.

    A hop-0 tile is solved from its coast (boundary_conditions.storm_tide_source) under the volume
    cap, a hop>=1 tile from its lower partners' final depths along their shared sides
    (eikonal_runner.TileScenarioRunner.solve). With no stations or no wet partner side, an all-zero
    depth is written ("definitely dry") and logged to
    `model_outputs/skipped_tiles/{tile_id}_{return_period}_{waterlevel_name}.txt`.

    `mem_mb` (eikonal_runner.estimate_eikonal_mem_mb) lets Snakemake throttle concurrency under
    `--resources mem_mb=<N>`; leave headroom (~80% of RAM). On `MemoryError` the tile is marked in
    `model_outputs/oom_tiles/{tile_id}.txt` and the job fails without output; the tile's other
    scenarios then fail at once until the marker is removed (give the jobs more memory first).
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        boundaries=rules.extract_boundaries.output.boundaries,
        tile_grid=config["tile_grid"]["path"],  # hop_distance and the partners
        lower_partner_waterdepths=_lower_partner_waterdepths,
        hydrograph=_hydrograph_input,
        static_level=_static_level_input,
    output:
        waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results", "solve",
            "waterdepth_{return_period}_{waterlevel_name}.tif",
        ),
    params:
        stage="solve",
        model_outputs=config["simulation"]["model_outputs"],
        # The partners' dem/mask/lake_river_surface are preprocessing inputs (shared per calibration
        # group), not results.
        preprocessing_inputs_dir=_preprocessing_or_model_outputs,
        tile_grid_path=config["tile_grid"]["path"],
        # Same value as at tile-generation time (wet/dry classification).
        ocean_code=config["tile_generation"]["ocean_code"],
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
        hydrograph_path=str(storm_tide_hydrograph_path(config)),
    resources:
        mem_mb=_eikonal_mem_mb,
    script:
        "../scripts/run_eikonal.py"


rule run_eikonal:
    """Write a tile's final flood depth for one return period and SLR scenario.

    Its first solve (solve_eikonal), updated once from its same-hop partners' first solves where
    they stand more than simulation.flooding.exchange_tolerance_m above its own side
    (eikonal_runner.TileScenarioRunner.update). Memory and out-of-memory handling as solve_eikonal.
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        tile_grid=config["tile_grid"]["path"],
        solve=rules.solve_eikonal.output.waterdepth,
        same_partner_solves=_same_partner_solves,
        static_level=_static_level_input,
    output:
        waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results",
            "waterdepth_{return_period}_{waterlevel_name}.tif",
        ),
    params:
        stage="update",
        model_outputs=config["simulation"]["model_outputs"],
        preprocessing_inputs_dir=_preprocessing_or_model_outputs,
        tile_grid_path=config["tile_grid"]["path"],
        ocean_code=config["tile_generation"]["ocean_code"],
        n_scenarios_per_tile=len(RETURN_PERIODS) * len(WATERLEVEL_NAMES),
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
    resources:
        mem_mb=_eikonal_mem_mb,
    script:
        "../scripts/run_eikonal.py"


rule solve_static_inundation:
    """Solve a tile's static flood, its permanent inundation (p = 1 of the EAI), for one SLR scenario.

    The two-component solve without the storm tide (eikonal_runner.TileScenarioRunner.solve with
    output_paths.STATIC_EVENT): the sea stands at the static level (MDT + 2020 offset + SLR
    fingerprint) along a hop-0 tile's coastline; a hop>=1 tile starts from its lower partners' final
    static flood along their shared sides. Zeros where a hop-0 tile has no stations.
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        boundaries=rules.extract_boundaries.output.boundaries,
        tile_grid=config["tile_grid"]["path"],
        lower_partner_static_waterdepths=_lower_partner_static_waterdepths,
        static_level=_static_flood_input,
    output:
        static_waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results", "solve",
            "static_waterdepth_{waterlevel_name}.tif",
        ),
    params:
        stage="solve",
        model_outputs=config["simulation"]["model_outputs"],
        preprocessing_inputs_dir=_preprocessing_or_model_outputs,
        tile_grid_path=config["tile_grid"]["path"],
        ocean_code=config["tile_generation"]["ocean_code"],
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
        fingerprint_return_period=RETURN_PERIODS[0],
    script:
        "../scripts/run_static_inundation.py"


rule run_static_inundation:
    """Write a tile's final static flood for one SLR scenario.

    Its first solve (solve_static_inundation), updated once from its same-hop partners' first
    solves as run_eikonal.
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        friction=rules.compute_friction.output.friction,
        lake_river_surface=rules.compute_lake_river_surface.output.lake_river_surface,
        tile_grid=config["tile_grid"]["path"],
        solve=rules.solve_static_inundation.output.static_waterdepth,
        same_partner_static_solves=_same_partner_static_solves,
        static_level=_static_flood_input,
    output:
        static_waterdepth=os.path.join(
            config["simulation"]["model_outputs"], "{tile_id}", "results",
            "static_waterdepth_{waterlevel_name}.tif",
        ),
    params:
        stage="update",
        model_outputs=config["simulation"]["model_outputs"],
        preprocessing_inputs_dir=_preprocessing_or_model_outputs,
        tile_grid_path=config["tile_grid"]["path"],
        ocean_code=config["tile_generation"]["ocean_code"],
        flooding_config=config["simulation"]["flooding"],
        static_level_inputs=static_level_inputs(config),
        fingerprint_return_period=RETURN_PERIODS[0],
    script:
        "../scripts/run_static_inundation.py"
