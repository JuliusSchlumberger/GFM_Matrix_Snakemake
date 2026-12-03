"""Hydromt-version-independent config/catalog helpers for sfincs_tiles/.

src/config_utils.py fails to import under hydromt-sfincs-dev's hydromt 1.4.1
(`cannot import name 'setuplog' from 'hydromt.log'`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PRODUCT_HYDROGRAPHS_FILENAME = "GFM_storm_tide_hydrographs.nc"  # = boundaries.PRODUCT_HYDROGRAPHS_FILENAME
PRODUCT_LEVELS_FILENAME = "GFM_storm_tide_levels.nc"  # = boundaries.PRODUCT_LEVELS_FILENAME


def read_root(config_path: Path) -> Path:
    """Return ``paths.root`` from `config_path`, overridden by a sibling config_local.yml."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = (cfg.get("paths") or {}).get("root")

    local_path = config_path.parent / "config_local.yml"
    if local_path.exists():
        with open(local_path, encoding="utf-8") as f:
            local_cfg = yaml.safe_load(f) or {}
        local_root = (local_cfg.get("paths") or {}).get("root")
        if local_root:
            root = local_root

    if not root:
        raise ValueError(f"{config_path}: paths.root is not set - create snakemake_workflow/config/config_local.yml (copy config_local.yml.example) or pass a config that sets it (config_hpc.yml / a materialized scenario config)")
    return Path(root)


def load_config(config_path: Path) -> dict:
    """Return `config_path` merged one level deep with a sibling config_local.yml; placeholders unexpanded."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local_path = config_path.parent / "config_local.yml"
    if local_path.exists():
        with open(local_path, encoding="utf-8") as f:
            local_cfg = yaml.safe_load(f) or {}
        for key, val in local_cfg.items():
            cfg[key] = {**cfg[key], **val} if isinstance(val, dict) and isinstance(cfg.get(key), dict) else val
    return cfg


def expand(value: str, substitutions: dict[str, str]) -> str:
    """Replace every ``{placeholder}`` of `substitutions` in `value`, in their order."""
    for key, val in substitutions.items():
        value = value.replace(f"{{{key}}}", val)
    return value


# Twin of src/config_utils.py's path_substitutions: hydromt-sfincs-dev can't import src/config_utils.
# Pinned by tests/metric_parity_validation/validate_sfincs_src_parity.py.
def path_substitutions(paths: dict) -> dict[str, str]:
    """Return the expanded value of every placeholder the config's paths use.

    {root}, {code_root} and {run} are plain values; {processed_inputs_dir}, {figures_root},
    {investigations_root} and {run_root} are built from them. {variant} is empty.
    """
    subs = {"root": paths["root"], "code_root": paths.get("code_root", paths["root"]), "variant": ""}
    if "run" in paths:
        subs["run"] = paths["run"]
    for key in ("processed_inputs_dir", "figures_root", "investigations_root", "run_root"):
        if key in paths:
            subs[key] = expand(paths[key], subs)
    return subs


def _config_and_substitutions(config_path: Path) -> tuple[dict, dict[str, str]]:
    cfg = load_config(config_path)
    return cfg, path_substitutions({**cfg["paths"], "root": str(read_root(config_path))})


def read_figures_root(config_path: Path) -> Path:
    """Return ``paths.figures_root``, falling back to ``{root}/figures`` if unset."""
    cfg, subs = _config_and_substitutions(config_path)
    return Path(expand(cfg["paths"].get("figures_root", "{root}/figures"), subs))


def mdt_converted(config_path: Path) -> bool:
    """Return `boundary_conditions.mdt_correction.convert_conventions` (src/boundaries.mdt_converted)."""
    return bool(load_config(config_path)["boundary_conditions"]["mdt_correction"]["convert_conventions"])


def storm_tide_hydrograph_path(config_path: Path) -> Path:
    """Return the hydrograph NetCDF of ``boundary_conditions.storm_tide_source``.

    YAML-only copy of src/boundaries.storm_tide_hydrograph_path (same file names), for the
    hydromt-sfincs-dev env.
    """
    cfg, subs = _config_and_substitutions(config_path)
    source = cfg["boundary_conditions"]["storm_tide_source"]
    if source == "coast_rp":
        return Path(expand(cfg["boundary_conditions"]["coast_hg_path"], subs))
    if source != "gfm_product":
        raise ValueError(f"boundary_conditions.storm_tide_source must be gfm_product or coast_rp, not {source!r}")
    return Path(expand(cfg["boundary_conditions"]["storm_tide_product_dir"], subs)) / PRODUCT_HYDROGRAPHS_FILENAME


def tile_inputs_root(config_path: Path) -> Path:
    """Return the directory holding production's per-tile inputs, ``<it>/<tile_id>/inputs``.

    ``simulation.preprocessing_inputs_dir``, else ``simulation.model_outputs``, as
    snakemake_workflow/scripts/run_eikonal_cli.py reads them.
    """
    cfg, subs = _config_and_substitutions(config_path)
    simulation = cfg["simulation"]
    return Path(expand(simulation.get("preprocessing_inputs_dir") or simulation["model_outputs"], subs))


def tile_grid_path(config_path: Path) -> Path:
    """Return ``tile_grid.path``, the production tile grid."""
    cfg, subs = _config_and_substitutions(config_path)
    return Path(expand(cfg["tile_grid"]["path"], subs))


def msl_inputs(config_path: Path) -> tuple[Path, bool, float | None]:
    """Return (MDT station file, convert_mdt, static_level_m) for local_msl.msl_station_levels.

    YAML-only twin of src/boundaries.static_level_inputs' MSL part, for hydromt-sfincs-dev.
    """
    from local_msl import MDT_STATIONS_FILENAME

    cfg, subs = _config_and_substitutions(config_path)
    static_level_m = cfg["boundary_conditions"].get("static_level_m")
    return (Path(subs["processed_inputs_dir"]) / MDT_STATIONS_FILENAME, mdt_converted(config_path),
            None if static_level_m is None else float(static_level_m))


def storm_tide_product_levels_path(config_path: Path) -> Path | None:
    """Return the product's level NetCDF, or None when ``storm_tide_source`` is coast_rp."""
    cfg, subs = _config_and_substitutions(config_path)
    if cfg["boundary_conditions"]["storm_tide_source"] != "gfm_product":
        return None
    return Path(expand(cfg["boundary_conditions"]["storm_tide_product_dir"], subs)) / PRODUCT_LEVELS_FILENAME


def resolve_catalog_path(catalog_path: Path, root: Path, source_name: str) -> Path:
    """Return `root` / the catalog entry's relative ``path`` (no hydromt driver parsing)."""
    with open(catalog_path, encoding="utf-8") as f:
        catalog = yaml.safe_load(f)
    if source_name not in catalog:
        raise KeyError(f"{source_name!r} not found in {catalog_path}")
    return Path(root) / catalog[source_name]["path"]
