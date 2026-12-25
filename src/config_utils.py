"""Shared config-parsing and data-catalog helpers used across the workflow."""

from __future__ import annotations

import csv
import logging
import os
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, TypeVar

import yaml

if TYPE_CHECKING:
    import hydromt

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Pause between attempts of `retry_transient_io`.
RETRY_DELAY_S = 5.0
# Pauses of `path_ready` while no parent directory of the path answers (the share is down).
UNREACHABLE_BACKOFF_S = (5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0, 60.0)

# RasterioIOError is an OSError, but fiona DriverError and pyogrio
# DataSourceError are not, though both are raised for transient blips on the shared data root.
_TRANSIENT_IO_EXCEPTION_TYPES: list[type[BaseException]] = [FileNotFoundError, OSError]
try:
    from fiona.errors import DriverError as _FionaDriverError
    _TRANSIENT_IO_EXCEPTION_TYPES.append(_FionaDriverError)
except ImportError:
    pass
try:
    from pyogrio.errors import DataSourceError as _PyogrioDataSourceError
    _TRANSIENT_IO_EXCEPTION_TYPES.append(_PyogrioDataSourceError)
except ImportError:
    pass
_TRANSIENT_IO_EXCEPTIONS = tuple(_TRANSIENT_IO_EXCEPTION_TYPES)


def retry_transient_io(fn: Callable[..., _T], *args, retries: int = 4, delay_s: float | None = None, **kwargs) -> _T:
    """Call ``fn(*args, **kwargs)``, retrying on transient I/O errors.

    SMB blips on the shared data root (``paths.root``) raise errors for files that exist; none of
    rasterio/fiona/geopandas/xarray retry. A truly missing file still raises
    after `retries` attempts (`delay_s` seconds apart, default RETRY_DELAY_S).
    """
    delay_s = RETRY_DELAY_S if delay_s is None else delay_s
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except _TRANSIENT_IO_EXCEPTIONS as e:
            last_err = e
            if attempt < retries:
                logger.warning("[retry %d/%d] %s failed: %s - retrying in %.0fs",
                               attempt, retries - 1, getattr(fn, "__name__", fn), e, delay_s)
                time.sleep(delay_s)
    raise last_err


def atomic_write(
    output_path: str | Path,
    write_fn: Callable[[Any], None],
    mode: str = "w",
    opener: Callable[..., Any] = open,
    **open_kwargs,
) -> None:
    """Write a file atomically via a temp file + ``os.replace``.

    A killed job never leaves a truncated file that resumable pipelines would
    treat as complete. ``write_fn(f)`` receives the handle returned by
    ``opener(tmp_path, mode, **open_kwargs)`` (a context manager; ``open`` by
    default, e.g. ``rasterio.open`` for rasters). The PID suffix of the temp
    file keeps concurrent writers off each other's temp file.
    """
    output_path = Path(output_path)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp{os.getpid()}")
    try:
        with retry_transient_io(opener, tmp_path, mode, **open_kwargs) as f:
            write_fn(f)
        retry_transient_io(os.replace, tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _nearest_parent_lists(path: Path) -> bool:
    # True if the nearest existing parent directory of `path` can be listed: the share is up.
    for parent in path.parents:
        try:
            os.stat(parent)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        try:
            with os.scandir(parent) as entries:
                next(entries, None)
            return True
        except OSError:
            return False
    return False


def path_ready(path: str | Path) -> bool:
    """Return whether `path` exists, telling a missing file from an unreachable share.

    "Not found" is believed only when the nearest existing parent directory lists: the share
    is up, so the file is missing and the answer comes without waiting. While no parent
    answers, or the stat fails with another OSError, the check waits (UNREACHABLE_BACKOFF_S)
    and then raises the last error, so a mount blip never reads as a missing file.
    ``os.path.exists()`` swallows OSError and cannot tell the two apart.
    """
    path = Path(path)
    last_err: OSError | None = None
    for pause_s in (*UNREACHABLE_BACKOFF_S, None):
        try:
            os.stat(path)
            return True
        except FileNotFoundError as e:
            last_err = e
            if _nearest_parent_lists(path):
                # A blip may have ended between the two calls.
                try:
                    os.stat(path)
                    return True
                except FileNotFoundError:
                    return False
                except OSError as e2:
                    last_err = e2
        except OSError as e:
            last_err = e
        if pause_s is None:
            break
        logger.warning("[retry] %s: %s - shared data root unreachable? retrying in %.0fs", path, last_err, pause_s)
        time.sleep(pause_s)
    raise OSError(f"{path}: no parent directory answers ({last_err}); is the shared data root mounted?") from last_err


def _deep_merge(base: dict, override: dict) -> dict:
    # Deep merge, matching Snakemake's multi-configfile semantics.
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _expand_paths(obj: Any, substitutions: dict[str, str]) -> Any:
    # Also imported by the root Snakefile and flood_variants, so all expand paths identically.
    if isinstance(obj, str):
        for key, val in substitutions.items():
            obj = obj.replace(f"{{{key}}}", val)
        return obj
    if isinstance(obj, dict):
        return {k: _expand_paths(v, substitutions) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_paths(v, substitutions) for v in obj]
    return obj


def path_substitutions(paths: dict) -> dict[str, str]:
    """Return the expanded value of every placeholder the config's paths use.

    {root} and {production_run} are plain values, {run} may name {production_run};
    {processed_inputs_dir}, {figures_root}, {investigations_root}, {run_root} and
    {production_run_root} are built from them. {variant} is empty: a flood-model variant's config
    has it replaced already (flood_variants.variant_config).
    """
    subs = {"root": paths["root"], "variant": "", "production_run": paths["production_run"]}
    subs["run"] = _expand_paths(paths["run"], subs)
    for key in ("processed_inputs_dir", "figures_root", "investigations_root", "run_root", "production_run_root"):
        subs[key] = _expand_paths(paths[key], subs)
    return subs


def load_config(config_path: str | Path, extra_override: str | Path | None = None) -> dict:
    """Load config.yml the same way the root Snakefile does, for standalone scripts.

    Layers: config.yml < sibling config_local.yml < `extra_override` (skipped
    if missing; HPC callers use `load_hpc_config`). Then expands the placeholders of
    `path_substitutions` everywhere.
    """
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    local_path = config_path.parent / "config_local.yml"
    if local_path.exists():
        with open(local_path, encoding="utf-8") as f:
            local_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, local_config)

    if extra_override is not None and Path(extra_override).exists():
        with open(extra_override, encoding="utf-8") as f:
            override_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, override_config)

    if not config["paths"].get("root"):
        raise ValueError(f"{config_path}: paths.root is not set - create snakemake_workflow/config/config_local.yml (copy config_local.yml.example) or pass a config that sets it (config_hpc.yml / a materialized scenario config)")
    return _expand_paths(config, path_substitutions(config["paths"]))


HPC_SITE_CONFIG_MISSING = (
    "snakemake_workflow/config/config_hpc.yml not found: copy snakemake_workflow/config/config_hpc.example.yml "
    "to snakemake_workflow/config/config_hpc.yml and fill in your site values"
)


def has_hpc_site_values(config: dict) -> bool:
    """Return whether `config` carries the HPC site values (hpc.python.gfm set).

    config.yml leaves them empty; config_hpc.yml sets them, and so does every
    resolved_config.yml a generator writes from the layered config.
    """
    return bool(((config.get("hpc") or {}).get("python") or {}).get("gfm"))


def load_hpc_config(config_path: str | Path) -> dict:
    """Load `config_path` as the HPC jobs see it: `load_config` + sibling config_hpc.yml.

    A config without a sibling config_hpc.yml must already carry the site values,
    as the resolved_config.yml that chained on-node generators read; otherwise
    raises FileNotFoundError naming the example file to copy.
    """
    config_path = Path(config_path)
    site_path = config_path.parent / "config_hpc.yml"
    if site_path.exists():
        return load_config(config_path, extra_override=site_path)
    config = load_config(config_path)
    if not has_hpc_site_values(config):
        raise FileNotFoundError(f"{HPC_SITE_CONFIG_MISSING} ({config_path} has no hpc site values either)")
    return config


def materialize_config(
    base_config_path: str | Path,
    overrides: list[str | Path | dict],
    output_path: str | Path | None = None,
) -> dict:
    """Deep-merge config.yml + config_local.yml (if present) + `overrides`.

    `overrides` are YAML paths (missing ones skipped) or dicts, applied in
    order. Not path-expanded: the output is a `load_config` input and must not
    bake in this machine's {root}. Written via `atomic_write` if `output_path`.
    """
    base_config_path = Path(base_config_path)
    with open(base_config_path, encoding="utf-8") as f:
        merged = yaml.safe_load(f)

    local_path = base_config_path.parent / "config_local.yml"
    if local_path.exists():
        with open(local_path, encoding="utf-8") as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})

    for override in overrides:
        if isinstance(override, dict):
            merged = _deep_merge(merged, override)
            continue
        override_path = Path(override)
        if override_path.exists():
            with open(override_path, encoding="utf-8") as f:
                merged = _deep_merge(merged, yaml.safe_load(f) or {})

    if output_path is not None:
        atomic_write(output_path, lambda f: yaml.safe_dump(merged, f, sort_keys=False), encoding="utf-8")

    return merged


_REPO_ROOT = Path(__file__).resolve().parents[1]


def catalog_paths(config: dict) -> list[Path]:
    """Return paths.hydromt_data_catalog (one path or a list, relative to the repository) as paths."""
    catalogs = config["paths"]["hydromt_data_catalog"]
    return [_REPO_ROOT / c for c in ([catalogs] if isinstance(catalogs, (str, Path)) else catalogs)]


def load_data_catalog(config: dict) -> hydromt.DataCatalog:
    """Return the data catalog of paths.hydromt_data_catalog, its relative paths under paths.root."""
    return get_data_catalog(catalog_paths(config), root=config["paths"]["root"])


def catalog_source_path(config: dict, name: str) -> Path:
    """Return data-catalog entry `name`'s path under paths.root, read from the YAML without hydromt.

    A later catalog of paths.hydromt_data_catalog wins on a name in several, as in get_data_catalog.
    """
    entry = None
    for catalog in catalog_paths(config):
        with open(catalog, encoding="utf-8") as f:
            entry = (yaml.safe_load(f) or {}).get(name, entry)
    if entry is None:
        raise KeyError(f"data catalog entry {name!r} is in none of {config['paths']['hydromt_data_catalog']}")
    return Path(config["paths"]["root"]) / entry["path"]


def get_data_catalog(
    catalog_path: str | Path | list[str | Path],
    logger_name: str = "snakemake_workflow",
    root: str | Path | None = None,
) -> hydromt.DataCatalog:
    """Return a HydroMT DataCatalog loaded from `catalog_path`.

    `catalog_path` may be a list of paths, loaded in order onto one
    DataCatalog (confirmed: hydromt.DataCatalog.from_yml merges sources
    across repeated calls rather than replacing them) - a later catalog's
    source wins on a key collision. `root` overrides the catalog's own root
    for relative source paths (pass config paths.root) and applies to every
    path in the list. The three get_* read methods are wrapped with
    `retry_transient_io` on this instance only.
    """
    import hydromt
    from hydromt.log import setuplog

    catalog = hydromt.DataCatalog(logger=setuplog(logger_name, log_level=10))
    paths = [catalog_path] if isinstance(catalog_path, (str, Path)) else catalog_path
    for p in paths:
        catalog.from_yml(str(p), root=str(root) if root is not None else None)

    for _method_name in ("get_rasterdataset", "get_dataframe", "get_geodataframe"):
        _orig = getattr(catalog, _method_name)
        setattr(catalog, _method_name, partial(retry_transient_io, _orig))
    return catalog


def merged_waterlevel_names(bc_cfg: dict, adapt_cfg: dict) -> list[str]:
    """Union of boundary_conditions.waterlevel_names and adaptation.slr_intensities.

    Names are "SLR_<mm>", sorted ascending by mm: callers feed them to
    np.interp/pchip_interpolate, which need strictly increasing x.
    """
    names = list(dict.fromkeys(bc_cfg["waterlevel_names"] + adapt_cfg["slr_intensities"]))
    return sorted(names, key=lambda s: int(s.split("_")[1]))


def design_waterlevel_names(protection_cfg: dict, adapt_cfg: dict) -> list[str]:
    """Return the design SLRs by mm: the baseline, adaptation.slr_intensities and the extra design levels."""
    names = dict.fromkeys([protection_cfg["baseline_waterlevel_name"], *adapt_cfg["slr_intensities"],
                           *protection_cfg["extra_design_waterlevel_names"]])
    return sorted(names, key=lambda s: int(s.split("_")[1]))


def return_period_label(rp: int) -> str:
    """Return the "RP100" form of a return period given in years (a config list entry).

    "RP100" (the Snakemake `return_period` wildcard) is what every output CSV's
    `return_period` column holds; config lists hold plain ints.
    """
    return f"RP{int(rp)}"


def return_period_years(label: str) -> int:
    """Return the integer years of an "RP100"-form return period, for numeric axes and sorting.

    Raises
    ------
    ValueError
        If `label` is not of the form "RP<int>".
    """
    s = str(label)
    if not (s.startswith("RP") and s[2:].isdigit()):
        raise ValueError(f'return period {label!r} is not of the form "RP<years>"')
    return int(s[2:])


def dem_source_by_tile(config: dict, tile_ids: Iterable[int] = ()) -> dict[int, str]:
    """Return tile_id -> dem_source from simulation.dem_source_manifest (empty: all deltadtm).

    Raises ValueError if a manifest leaves out any of `tile_ids`.
    """
    manifest = config["simulation"]["dem_source_manifest"]
    if not manifest:
        return {}
    with open(manifest, newline="") as f:
        sources = {int(row["tile_id"]): row["dem_source"] for row in csv.DictReader(f)}
    unlisted = sorted(set(tile_ids) - set(sources))
    if unlisted:
        raise ValueError(f"{manifest} gives no dem_source for {len(unlisted)} tile(s), e.g. {unlisted[:5]}")
    return sources


def dem_source_meta(catalog: hydromt.DataCatalog, source: str, key: str, default: Any, root: str | Path) -> Any:
    """Return catalog meta `key` of a DEM source ({root} expanded).

    `default` is deltadtm's value, as its catalog entry declares no DEM meta. Any other source
    must declare `key` (KeyError otherwise), unless `default` is None: an optional key.
    """
    meta = catalog.get_source(source).meta or {}
    if key in meta:
        value = meta[key]
    elif source == "deltadtm" or default is None:
        value = default
    else:
        raise KeyError(f"DEM source {source!r} declares no {key!r} in its data-catalog meta; "
                       f"only deltadtm falls back to {default!r}")
    return value.format(root=str(root)) if isinstance(value, str) else value
