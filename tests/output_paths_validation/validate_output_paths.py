"""Pin src/output_paths against the output patterns the Snakemake rules spell out."""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import output_paths as op  # noqa: E402

RULES = REPO / "snakemake_workflow" / "rules"


def _rule_patterns(smk: str, root_key: str) -> set[str]:
    # os.path.join(config[...]["<root_key>"], "a", "b.tif") -> "a/b.tif"
    text = (RULES / smk).read_text(encoding="utf-8")
    call = r'os\.path\.join\(\s*config\["\w+"\]\["%s"\],((?:\s*"[^"]*",?)+)\s*\)' % root_key
    return {"/".join(re.findall(r'"([^"]*)"', m.group(1))) for m in re.finditer(call, text)}


def _relative(path: Path) -> str:
    return path.relative_to("ROOT").as_posix()


def test_tile_waterdepth_matches_run_eikonal_output() -> None:
    path = op.tile_waterdepth("ROOT", "{tile_id}", "{return_period}", "{waterlevel_name}")
    assert _relative(path) in _rule_patterns("simulation.smk", "model_outputs")


def test_chunk_paths_match_postprocessing_outputs() -> None:
    patterns = _rule_patterns("postprocessing.smk", "merged_outputs")
    for path in (op.merged_waterdepth("ROOT", "{chunk_id}", "{return_period}", "{waterlevel_name}"),
                 op.flood_fraction("ROOT", "{chunk_id}", "{return_period}", "{waterlevel_name}"),
                 op.exposure_population_grid("ROOT", "{chunk_id}"),
                 op.exposure_geogunit_grid("ROOT", "{chunk_id}")):
        assert _relative(path) in patterns, _relative(path)
