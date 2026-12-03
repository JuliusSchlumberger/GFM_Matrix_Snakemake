"""Named flood-model variants compared against SFINCS and the local hazard maps.

Each variant is an override of `simulation.flooding`; `variant_flooding` applies one with its
parameter, and sets correction C. Stdlib only, so both conda envs import it.
"""

from __future__ import annotations

import copy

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


def base_variant(name: str) -> str:
    """Return the uncapped variant whose solve `name` caps (`name` itself when uncapped)."""
    return name.removesuffix("_cap") if VARIANTS[name]["cap"] else name


def parameter_key(name: str) -> str | None:
    """Return the `simulation.flooding` key of the variant's parameter (None: bathtubs)."""
    source = VARIANTS[name]["friction_source"]
    return None if source is None else PARAMETER_KEY[source]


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
               ("visualization", "output_dir"), ("validation", "output_dir"),
               ("validation", "flood_totals_dir"), ("hpc", "jobs_dir"))


def _replace_tokens(obj, values: dict[str, str]):
    if isinstance(obj, str):
        for key, value in values.items():
            obj = obj.replace(f"{{{key}}}", value)
        return obj
    if isinstance(obj, dict):
        return {k: _replace_tokens(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_tokens(v, values) for v in obj]
    return obj


def variant_config(config: dict, name: str, parameter: float | None = None) -> dict:
    """Return a copy of a (materialized) scenario config running variant `name`.

    The run root moves to "<paths.run>__<name>" and OUTPUT_KEYS and validation.runs move with it;
    every other path keeps the base run's location, the per-tile inputs among them. The
    "{variant}" token becomes "__<name>", so {config:NAME{variant}} and the paths of other runs
    written with it follow this variant (in a base config it is empty, config_utils.path_substitutions).
    """
    run = config["paths"]["run"]
    base_run = {"run_root": config["paths"]["run_root"].replace("{run}", run), "run": run, "variant": ""}
    moving = {(s, k): config[s][k] for s, k in (*OUTPUT_KEYS, ("paths", "run_root")) if (config.get(s) or {}).get(k)}
    runs = (config.get("validation") or {}).get("runs")
    out = _replace_tokens(config, base_run)
    for (section, key), value in moving.items():
        out[section][key] = value
    if runs:
        out["validation"]["runs"] = copy.deepcopy(runs)
    out["paths"]["run"] = f"{run}__{name}"
    sim = out["simulation"]
    sim["preprocessing_inputs_dir"] = (sim.get("preprocessing_inputs_dir")
                                       or _replace_tokens(config["simulation"]["model_outputs"], base_run))
    sim["flooding"] = variant_flooding(sim["flooding"], name, parameter)
    return _replace_tokens(out, {"variant": f"__{name}"})
