"""Default data locations of the boundary-forcing study, read from the config when called.

`<study>` in the scripts' usage lines is `study_dir()`: <paths.investigations_root>/boundary_forcing.
"""

import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config_utils import catalog_source_path, load_config  # noqa: E402

CONFIG = REPO / "snakemake_workflow" / "config" / "config.yml"


# Pool workers call these helpers per task: read each config once per process.
@lru_cache(maxsize=None)
def _config(config_path: str) -> dict:
    return load_config(config_path)


def study_dir(config_path: str | Path = CONFIG) -> Path:
    """Return the study's data folder, <paths.investigations_root>/boundary_forcing."""
    return Path(_config(str(config_path))["paths"]["investigations_root"]) / "boundary_forcing"


def catalog_path(source: str, config_path: str | Path = CONFIG) -> Path:
    """Return the path of data-catalog entry `source` (e.g. coast_rp, gesla, ibtracs)."""
    return catalog_source_path(_config(str(config_path)), source)
