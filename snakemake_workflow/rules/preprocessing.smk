"""Rules for preprocessing per-tile model inputs into `{preprocessing_inputs_dir}/{tile_id}/inputs/`.

`_preprocessing_inputs_dir` defaults to `simulation.model_outputs`. Calibration
sweeps whose points only change solver-runtime/exposure parameters can point it
at a group-level shared directory; model_outputs must stay per-run because
results/waterdepth_*.tif filenames carry no sweep-point tag.
"""

_preprocessing_inputs_dir = config["simulation"]["preprocessing_inputs_dir"] or config["simulation"]["model_outputs"]


rule compute_geoid_offset_raster:
    """Compute the global EGM2008 -> XGM2019e geoid-offset field once, as a GeoTIFF.

    Not tile-wildcarded: the field is global, so extract_dem reads a
    reprojected window of it instead of resynthesizing harmonics (pyshtools).
    """
    input:
        egm2008_gfc=_data_catalog.get_source("egm2008_geoid").path,
        xgm2019e_gfc=_data_catalog.get_source("xgm2019e").path,
    output:
        offset_raster=_vc_cfg["offset_raster_path"],
    script:
        "../scripts/compute_geoid_offset_raster.py"


rule compute_goco06s_absolute_raster:
    """Compute GOCO06s's own absolute geoid-height field once, as a GeoTIFF.

    Needed by a local DEM source's vertical-datum bridge (e.g. odn_osgm15), not by
    any deltadtm tile - see extract_dem's native_datum / vertical_datum.py.
    """
    input:
        goco06s_gfc=_data_catalog.get_source("goco06s").path,
    output:
        absolute_raster=_vc_cfg["goco06s_absolute_raster_path"],
    script:
        "../scripts/compute_goco06s_absolute_raster.py"


rule extract_tile_geometry:
    """Extract a single tile's geometry from the tile grid."""
    input:
        tile_grid=config["tile_grid"]["path"],
    output:
        tile_geometry=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "tile_geometry.gpkg"),
    script:
        "../scripts/extract_tile_geometry.py"


rule compute_model_bbox:
    """Compute a tight model domain bbox from DeltaDTM extent and ocean areas."""
    input:
        tile_geometry=rules.extract_tile_geometry.output.tile_geometry,
    output:
        model_bbox=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "model_bbox.json"),
    params:
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        buffer_arcsec=config["simulation"]["model_bbox_buffer_arcsec"],
        elevation_threshold_m=config["tile_generation"]["elev_threshold_m"],
    script:
        "../scripts/compute_model_bbox.py"


rule extract_dem:
    """Clip the DEM to the model bbox and geoid-correct it to XGM2019e.

    `dem_source` is `deltadtm` (native_datum egm2008) for every tile unless
    `simulation.dem_source_manifest` names it otherwise - see Snakefile's
    `_dem_source_for_tile`/`_dem_source_meta_for_tile` (local-input
    validation, docs/findings/local_input_validation.md). A tile of a projected
    fine tiling is cut to its exact square instead of the model bbox.
    """
    input:
        model_bbox=rules.compute_model_bbox.output.model_bbox,
        tile_geometry=rules.extract_tile_geometry.output.tile_geometry,
        geoid_offset_raster=rules.compute_geoid_offset_raster.output.offset_raster,
        gebco=_data_catalog.get_source("gebco").path,
        # Only the ODN/NAVD88 bridges need GOCO06s's absolute geoid (vertical_datum.py).
        goco06s_absolute_raster=lambda wc: (
            [rules.compute_goco06s_absolute_raster.output.absolute_raster]
            if _dem_source_meta_for_tile(wc.tile_id, "native_datum", "egm2008") in HYBRID_GRID_BRIDGES
            else []
        ),
    output:
        dem=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "dem.tif"),
    params:
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        raster_config=config["raster_format"],
        dem_gap_fill_cfg=config["simulation"]["dem_gap_fill"],
        dem_source=lambda wc: _dem_source_for_tile(wc.tile_id),
        native_datum=lambda wc: _dem_source_meta_for_tile(wc.tile_id, "native_datum", "egm2008"),
        hybrid_grid_raster=lambda wc: _dem_source_meta_for_tile(wc.tile_id, "hybrid_grid_raster_path", None),
        flat_fill_value=lambda wc: _dem_source_meta_for_tile(wc.tile_id, "flat_fill_value", None),
    script:
        "../scripts/extract_dem.py"


rule extract_dem_mask:
    """Clip the DEM-validity mask and reproject it onto the DEM grid for a single tile.

    A local dem_source (docs/findings/local_input_validation.md local-input validation) derives its own mask
    from its raw nodata footprint instead - see `rasters.extract_local_dem_mask`.
    """
    input:
        dem=rules.extract_dem.output.dem,
        gebco=_data_catalog.get_source("gebco").path,
    output:
        mask=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "mask.tif"),
    params:
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        raster_config=config["raster_format"],
        dem_source=lambda wc: _dem_source_for_tile(wc.tile_id),
        flat_fill_value=lambda wc: _dem_source_meta_for_tile(wc.tile_id, "flat_fill_value", None),
    script:
        "../scripts/extract_dem_mask.py"


rule compute_friction:
    """Compute the friction raster for a single tile from land use data."""
    input:
        dem=rules.extract_dem.output.dem,
    output:
        friction=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "friction.tif"),
    params:
        data_catalog=config["paths"]["hydromt_data_catalog"],
        data_catalog_root=config["paths"]["root"],
        default_friction=config["simulation"]["flooding"]["default_friction"],
        raster_config=config["raster_format"],
    script:
        "../scripts/compute_friction.py"


def _lower_partner_surfaces(wildcards):
    return expand(rules.compute_lake_river_surface.output.lake_river_surface,
                  tile_id=LOWER_PARTNERS[int(wildcards.tile_id)])


def _same_partner_first_surfaces(wildcards):
    return expand(rules.compute_first_lake_river_surface.output.lake_river_surface,
                  tile_id=SAME_PARTNERS[int(wildcards.tile_id)])


def _same_partner_second_surfaces(wildcards):
    return expand(rules.compute_second_lake_river_surface.output.lake_river_surface,
                  tile_id=SAME_PARTNERS[int(wildcards.tile_id)])


rule compute_first_lake_river_surface:
    """Compute a tile's lake/river ground from the sea and its lower partners only.

    Its same-hop partners root their channels that reach the sea only through this tile on it
    (compute_second_lake_river_surface).
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        mdt=static_level_inputs(config)["mdt_path"],
        lower_partner_surfaces=_lower_partner_surfaces,
        same_partner_surfaces=[],
    output:
        lake_river_surface=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "first",
                                        "lake_river_surface.tif"),
    params:
        settings=config["simulation"]["flooding"]["lake_river_surface"],
        knn=config["simulation"]["flooding"]["knn"],
        idw_power=config["simulation"]["flooding"]["idw_power"],
        static_level_inputs=static_level_inputs(config),
        raster_config=config["raster_format"],
    script:
        "../scripts/compute_lake_river_surface.py"


rule compute_second_lake_river_surface:
    """Compute a tile's lake/river ground one same-hop step from the sea.

    A channel reaching the sea only through a same-hop partner starts on that partner's first
    surface; a channel reaching it through two starts on the partner's second surface
    (compute_lake_river_surface).
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        mdt=static_level_inputs(config)["mdt_path"],
        lower_partner_surfaces=_lower_partner_surfaces,
        same_partner_surfaces=_same_partner_first_surfaces,
    output:
        lake_river_surface=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "second",
                                        "lake_river_surface.tif"),
    params:
        settings=config["simulation"]["flooding"]["lake_river_surface"],
        knn=config["simulation"]["flooding"]["knn"],
        idw_power=config["simulation"]["flooding"]["idw_power"],
        static_level_inputs=static_level_inputs(config),
        raster_config=config["raster_format"],
    script:
        "../scripts/compute_lake_river_surface.py"


rule compute_lake_river_surface:
    """Compute the ground of a tile's lake and river cells (simulation.flooding.lake_river_surface).

    On the DEM grid and the local MSL the solver uses (knn, idw_power, the MDT station file);
    every scenario of the tile and its partners read it. A hop>=1 tile's channels are rooted on
    its lower partners' surfaces, so those are built first; a channel reaching the sea only through
    one or two same-hop partners on the partner's second surface (compute_second_lake_river_surface).
    """
    input:
        dem=rules.extract_dem.output.dem,
        mask=rules.extract_dem_mask.output.mask,
        mdt=static_level_inputs(config)["mdt_path"],
        lower_partner_surfaces=_lower_partner_surfaces,
        same_partner_surfaces=_same_partner_second_surfaces,
    output:
        lake_river_surface=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", "lake_river_surface.tif"),
    params:
        settings=config["simulation"]["flooding"]["lake_river_surface"],
        knn=config["simulation"]["flooding"]["knn"],
        idw_power=config["simulation"]["flooding"]["idw_power"],
        static_level_inputs=static_level_inputs(config),
        raster_config=config["raster_format"],
    script:
        "../scripts/compute_lake_river_surface.py"


# Resolved once at parse time: rebuilding a HydroMT catalog per boundaries job
# (~5 s each, ~45x per tile) only for this static path dominated tile runtime.
_deltadtm_mask_dir = os.path.dirname(_data_catalog.get_source("deltadtm_mask").path)

_stations_cache_dir = config["boundary_conditions"]["stations_cache_dir"]
_stations_cache = os.path.join(_stations_cache_dir, "stations_{return_period}_{waterlevel_name}.gpkg")
_bc = config["boundary_conditions"]


# stations_cache_prebuilt: the caches are written outside the workflow (local design levels,
# preparation/cache_local_waterlevel_stations.py) and are plain inputs, never rebuilt from the
# global NetCDFs; a missing one stops the run.
if not _bc["stations_cache_prebuilt"]:
  rule cache_waterlevel_stations:
    """Cache one scenario's global water-level stations as a GeoPackage.

    The source NetCDF has no tile dimension, so parsing it once replaces a
    per-tile re-read. Not temp(): reused across runs. Shared, non-tile output:
    on HPC it must be built in the build_shared_inputs step
    (generate_hpc_preprocess_job.py) before any --nolock batch starts, to
    avoid concurrent-write races. The scenario NetCDF is an input, so rebuilding the levels
    (run_preparation.py boundary_conditions) re-runs the cache and every tile downstream.
    """
    input:
        scenario_nc=lambda wildcards: os.path.join(
            _bc["waterlevel_nc_dir"],
            _bc["nc_filename_template"].format(
                return_period=wildcards.return_period, waterlevel_name=wildcards.waterlevel_name,
            ),
        ),
    output:
        stations_cache=_stations_cache,
    params:
        bc_cfg={k: _bc[k] for k in ("waterlevel_nc_dir", "nc_filename_template", "nc_variable_template",
                                    "storm_tide_source")},
    script:
        "../scripts/cache_waterlevel_stations.py"


# Every (return period, SLR scenario) of the run, in one order for the caches and their names.
_SCENARIOS = [(rp, slr) for rp in RETURN_PERIODS for slr in WATERLEVEL_NAMES]


rule extract_boundaries:
    """Extract a tile's water level boundary points of every return period and SLR scenario.

    One file per tile (boundaries.BOUNDARIES_FILENAME), one level column per scenario.
    """
    input:
        tile_geometry=rules.extract_tile_geometry.output.tile_geometry,
        stations_caches=[_stations_cache.format(return_period=rp, waterlevel_name=slr) for rp, slr in _SCENARIOS],
    output:
        boundaries=os.path.join(_preprocessing_inputs_dir, "{tile_id}", "inputs", BOUNDARIES_FILENAME),
    params:
        bc_cfg={k: _bc[k] for k in ("station_search_buffer_deg", "station_search_min_size_deg",
                                    "connectivity_resolution_m", "connectivity_water_fraction_threshold")},
        mask_dir=_deltadtm_mask_dir,
        scenarios=_SCENARIOS,
    script:
        "../scripts/extract_boundaries.py"
