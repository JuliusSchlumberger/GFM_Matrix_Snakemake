"""Take a tile's SFINCS model, run and downscaled depths from another calibration of the same tile.

run_final_tile.sh calls it before the model build when ADOPT_SFINCS_FROM names that calibration: the
tile links the other's sfincs_model/ and records its own stamps instead of building and running SFINCS,
when the other's build, sfincs_run and downscale steps are current and were made from what this tile's
would be (the same production inputs, config entries, settings, return period and SLR scenario). Otherwise nothing
changes and the tile runs SFINCS itself. Runs in either env.

Usage:
    python adopt_sfincs_run.py --tile-dir <dir> --config <resolved_config.yml> --from-tile-dir <dir> \\
        --from-config <resolved_config.yml> [--setting KEY=VALUE ...]
--setting: the sfincs_run step's settings, as run_final_tile.sh passes them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import calibration_return_period, calibration_waterlevel_name  # noqa: E402
from tile_steps import MODEL_DIR, fingerprint, is_current, link_or_copy, parse_settings, record, stamp_path  # noqa: E402

ADOPTED_STEPS = ("build", "sfincs_run", "downscale")


def _comparable(stamp: dict, tile_dir: Path) -> dict:
    # Paths inside the tile folder relative to it, so two folders' stamps compare; the model files
    # are left out: they are what the tile takes over, and its stamps are recorded after linking them.
    inside, model = os.path.join(str(tile_dir), ""), os.path.join(str(tile_dir), MODEL_DIR, "")
    inputs = {(k[len(inside):] if k.startswith(inside) else k): v for k, v in stamp["inputs"].items()
              if not k.startswith(model)}
    return {**stamp, "inputs": inputs}


def adoption_blocker(tile_dir: Path, config_path: Path, from_dir: Path, from_config_path: Path,
                     run_settings: dict[str, str]) -> str | None:
    """Return why `tile_dir` cannot take over `from_dir`'s SFINCS steps, None when it can."""
    from config_utils import load_config

    if not from_dir.is_dir():
        return f"no {from_dir}"
    our_config, their_config = load_config(config_path), load_config(from_config_path)
    if calibration_return_period(our_config) != calibration_return_period(their_config):
        return "the calibrations run at different return periods"
    if calibration_waterlevel_name(our_config) != calibration_waterlevel_name(their_config):
        return "the calibrations run at different SLR scenarios"
    for step in ADOPTED_STEPS:
        stamp = stamp_path(from_dir, step)
        if not stamp.exists():
            return f"its {step} step has not run"
        theirs = json.loads(stamp.read_text(encoding="utf-8"))
        if not is_current(step, from_dir, from_config_path, theirs["settings"]):
            return f"its {step} step is not current"
        ours = fingerprint(step, tile_dir, config_path, run_settings if step == "sfincs_run" else {})
        if _comparable(theirs, from_dir) != _comparable(ours, tile_dir):
            return f"its {step} step was made from other inputs or settings"
    return None


def adopt(tile_dir: Path, config_path: Path, from_dir: Path, from_config_path: Path,
          run_settings: dict[str, str]) -> str | None:
    """Link `from_dir`'s sfincs_model/ into `tile_dir` and record its SFINCS steps; return why not, or None.

    Raises when the linked steps are not current afterwards.
    """
    blocker = adoption_blocker(tile_dir, config_path, from_dir, from_config_path, run_settings)
    if blocker is not None:
        return blocker
    source = from_dir / MODEL_DIR
    for src in sorted(p for p in source.rglob("*") if p.is_file()):
        dst = tile_dir / MODEL_DIR / src.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src, dst)
    for step in ADOPTED_STEPS:
        settings = run_settings if step == "sfincs_run" else {}
        record(step, tile_dir, config_path, settings)
        if not is_current(step, tile_dir, config_path, settings):
            raise RuntimeError(f"{tile_dir}: step {step} not current after linking {source}")
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--from-tile-dir", required=True, type=Path)
    parser.add_argument("--from-config", required=True, type=Path)
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    blocker = adopt(args.tile_dir, args.config, args.from_tile_dir, args.from_config, parse_settings(args.setting))
    if blocker is None:
        print(f"  took the SFINCS model, run and downscale of {args.from_tile_dir}")
    else:
        print(f"  runs SFINCS itself: {args.from_tile_dir}: {blocker}")


if __name__ == "__main__":
    main()
