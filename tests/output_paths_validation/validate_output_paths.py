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


def test_tile_event_paths_match_simulation_outputs() -> None:
    patterns = _rule_patterns("simulation.smk", "model_outputs")
    for event in ("{return_period}", op.STATIC_EVENT):
        for output in (op.tile_event_output, op.tile_event_solve_output):
            path = _relative(output("ROOT", "{tile_id}", event, "{waterlevel_name}"))
            assert path in patterns, path


def test_chunk_paths_match_postprocessing_outputs() -> None:
    patterns = _rule_patterns("postprocessing.smk", "merged_outputs")
    for path in (op.merged_waterdepth("ROOT", "{chunk_id}", "{return_period}", "{waterlevel_name}"),
                 op.merged_static_waterdepth("ROOT", "{chunk_id}", "{waterlevel_name}"),
                 op.land_mask("ROOT", "{chunk_id}"), op.exposure_land_grid("ROOT", "{chunk_id}"),
                 op.design_waterdepth("ROOT", "{chunk_id}", "{waterlevel_name}"),
                 op.design_floodplain("ROOT", "{chunk_id}", "{waterlevel_name}"),
                 op.exposure_fractions("ROOT", "{chunk_id}", "{return_period}", "{waterlevel_name}"),
                 op.static_exposure_fractions("ROOT", "{chunk_id}", "{waterlevel_name}"),
                 op.exposure_population_grid("ROOT", "{chunk_id}"),
                 op.exposure_geogunit_grid("ROOT", "{chunk_id}")):
        assert _relative(path) in patterns, _relative(path)
