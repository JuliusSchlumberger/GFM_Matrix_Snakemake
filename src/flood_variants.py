"""Named flood-model variants compared against SFINCS and the local hazard maps.

Each variant is an override of `simulation.flooding`; `variant_flooding` applies one with its
parameter, and sets correction C. Imports only the stdlib and config_utils, so both conda envs
import it.
"""

from __future__ import annotations

import copy
import csv

from config_utils import _expand_paths, retry_transient_io

# model (flood_model.FLOOD_MODELS), friction source of the attenuation, correction C on/off.
VARIANTS = {
    "bathtub": {"model": "bathtub", "friction_source": None, "cap": False},
    "bathtub_connected": {"model": "bathtub_connected", "friction_source": None, "cap": False},
    "bathtub_connected_cap": {"model": "bathtub_connected", "friction_source": None, "cap": True},
    "straight_line": {"model": "straight_line", "friction_source": "uniform", "cap": False},
    "straight_line_cap": {"model": "straight_line", "friction_source": "uniform", "cap": True},
    "eikonal_uniform": {"model": "eikonal", "friction_source": "uniform", "cap": False},
    "eikonal_landcover": {"model": "eikonal", "friction_source": "landcover", "cap": False},
    "eikonal_uniform_cap": {"model": "eikonal", "friction_source": "uniform", "cap": True},
    "eikonal_landcover_cap": {"model": "eikonal", "friction_source": "landcover", "cap": True},
}

# The config key a variant's calibrated parameter sets, by friction source.
PARAMETER_KEY = {"landcover": "friction_scale_factor", "uniform": "uniform_attenuation_m_per_km"}
PARAMETER_TAG = {"landcover": "fsf", "uniform": "rate"}

# "<variant>_best_per_tile" runs a variant with each tile at its own best parameter (TILE_PARAMETERS_KEY).
BEST_PER_TILE_SUFFIX = "_best_per_tile"
RUN_NAMES = (*VARIANTS, *(f"{v}{BEST_PER_TILE_SUFFIX}" for v, spec in VARIANTS.items() if spec["friction_source"]))
# simulation.flooding key, set only by a best-per-tile run: CSV (tile_id, parameter, source) with the
# parameter of every tile of the grid (scripts/write_tile_parameters.py). Absent from config.yml.
TILE_PARAMETERS_KEY = "tile_parameters"


def base_variant(name: str) -> str:
    """Return the uncapped variant whose solve `name` caps (`name` itself when uncapped)."""
    return name.removesuffix("_cap") if VARIANTS[name]["cap"] else name


def variant_flooding(flooding: dict, name: str, parameter: float | None = None) -> dict:
    """Return a copy of `simulation.flooding` set to variant `name`.

    `parameter` sets friction_scale_factor (land cover, per metre) or
    uniform_attenuation_m_per_km (uniform); None keeps the config's.
    """
    spec = VARIANTS[name]
    out = copy.deepcopy(flooding)
    out["model"] = spec["model"]
    if spec["friction_source"] is not None:
        out["friction_source"] = spec["friction_source"]
        if parameter is not None:
            out[PARAMETER_KEY[spec["friction_source"]]] = float(parameter)
    out["volume_cap"]["enabled"] = spec["cap"]
    return out


def split_run_name(name: str) -> tuple[str, bool]:
    """Return (variant, whether each tile has its own parameter) of a RUN_NAMES entry."""
    if name not in RUN_NAMES:
        raise ValueError(f"unknown flood-model run {name!r} (known: {', '.join(RUN_NAMES)})")
    return name.removesuffix(BEST_PER_TILE_SUFFIX), name.endswith(BEST_PER_TILE_SUFFIX)


def tile_flooding(flooding: dict, tile_id: int | str) -> dict:
    """Return `simulation.flooding` with the tile's own parameter, or unchanged without TILE_PARAMETERS_KEY."""
    path = flooding.get(TILE_PARAMETERS_KEY)
    if path is None:
        return flooding
    with retry_transient_io(open, path, encoding="utf-8", newline="") as f:
        values = {int(row["tile_id"]): float(row["parameter"]) for row in csv.DictReader(f)}
    if int(tile_id) not in values:
        raise ValueError(f"{path} has no parameter for tile {tile_id}")
    return {**flooding, PARAMETER_KEY[flooding["friction_source"]]: values[int(tile_id)]}


def run_key(name: str, parameter: float | None = None) -> str:
    """Return the label of one variant run, e.g. "eikonal_landcover_fsf0.25"."""
    spec = VARIANTS[name]
    key = name
    if spec["friction_source"] is not None and parameter is not None:
        key += f"_{PARAMETER_TAG[spec['friction_source']]}{parameter:g}"
    return key


# The outputs a variant run writes its own copy of, under its own run root; with validation.runs,
# the only keys whose {run} and {run_root} follow the variant.
OUTPUT_KEYS = (("simulation", "model_outputs"), ("postprocessing", "merged_outputs"),
               ("visualization", "output_dir"), ("validation", "output_dir"), ("hpc", "jobs_dir"))


def variant_config(config: dict, name: str, parameter: float | None = None) -> dict:
    """Return a copy of a (materialized) scenario config running `name`, one of RUN_NAMES.

    The run root moves to "<paths.run>__<name>" and OUTPUT_KEYS and validation.runs move with it;
    every other path keeps the base run's location, the per-tile inputs among them. The
    "{variant}" token becomes "__<name>", so {config:NAME{variant}} and the paths of other runs
    written with it follow this variant (in a base config it is empty, config_utils.path_substitutions).
    A best-per-tile run reads its tiles' parameters from tile_parameters.csv in its run root; `parameter`
    is then only the value write_tile_parameters.py gives tiles without a calibration.
    """
    variant, best_per_tile = split_run_name(name)
    run = config["paths"]["run"]
    base_run = {"run_root": config["paths"]["run_root"].replace("{run}", run), "run": run, "variant": ""}
    moving = {(s, k): config[s][k] for s, k in (*OUTPUT_KEYS, ("paths", "run_root")) if (config.get(s) or {}).get(k)}
    runs = config["validation"]["runs"]
    out = _expand_paths(config, base_run)
    for (section, key), value in moving.items():
        out[section][key] = value
    if runs:
        out["validation"]["runs"] = copy.deepcopy(runs)
    out["paths"]["run"] = f"{run}__{name}"
    sim = out["simulation"]
    sim["preprocessing_inputs_dir"] = (sim["preprocessing_inputs_dir"]
                                       or _expand_paths(config["simulation"]["model_outputs"], base_run))
    sim["flooding"] = variant_flooding(sim["flooding"], variant, parameter)
    if best_per_tile:
        sim["flooding"][TILE_PARAMETERS_KEY] = "{run_root}/tile_parameters.csv"
    return _expand_paths(out, {"variant": f"__{name}"})
