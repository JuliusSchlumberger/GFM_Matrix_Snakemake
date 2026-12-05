"""Read the paths the SFINCS calibration needs from the layered config (src/config_utils.load_config)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config  # noqa: E402


def read_root(config_path: Path) -> Path:
    """Return ``paths.root``."""
    return Path(load_config(config_path)["paths"]["root"])


def read_figures_root(config_path: Path) -> Path:
    """Return ``paths.figures_root``."""
    return Path(load_config(config_path)["paths"]["figures_root"])


def tile_inputs_root(config_path: Path) -> Path:
    """Return the directory holding production's per-tile inputs, ``<it>/<tile_id>/inputs``.

    ``simulation.preprocessing_inputs_dir``, else ``simulation.model_outputs``, as
    snakemake_workflow/scripts/run_eikonal_cli.py reads them.
    """
    simulation = load_config(config_path)["simulation"]
    return Path(simulation["preprocessing_inputs_dir"] or simulation["model_outputs"])


def tile_grid_path(config_path: Path) -> Path:
    """Return ``tile_grid.path``, the production tile grid."""
    return Path(load_config(config_path)["tile_grid"]["path"])
