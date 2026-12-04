"""Locate the global-deltas study's cross-SSP outputs (`delta_study_dirs`)."""

from pathlib import Path


def delta_study_dirs(deltas_config: dict) -> tuple[Path, Path]:
    """Return the folders of the global-deltas study's cross-SSP table and figures.

    One level above a deltas scenario's run root and its figure folder, shared by both SSP runs.
    """
    return Path(deltas_config["paths"]["run_root"]).parent, Path(deltas_config["visualization"]["output_dir"]).parent
