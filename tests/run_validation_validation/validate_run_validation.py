import os
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "validation"))
sys.path.insert(0, str(REPO / "src"))
import run_validation as rv  # noqa: E402
import validation as v  # noqa: E402


def _config() -> dict:
    return yaml.safe_load((REPO / "snakemake_workflow" / "config" / "config.yml").read_text(encoding="utf-8"))


def _benchmarks(cfg: dict):
    val_cfg = dict(cfg["validation"], benchmark_catalog=str(REPO / cfg["validation"]["benchmark_catalog"]))
    return v.load_benchmark_catalog(val_cfg)


def test_diagnostics_name_existing_benchmarks_regions_and_dems() -> None:
    cfg = _config()
    bench = _benchmarks(cfg)
    local = yaml.safe_load((REPO / "snakemake_workflow" / "config" / "data_catalog_local_input.yml").read_text())
    entries = cfg["validation"]["diagnostics"]
    assert len({e["name"] for e in entries}) == len(entries)
    for e in entries:
        assert ("bbox" in e) + ("region" in e) <= 1, e["name"]
        if e["benchmark"] != "sf_bay":
            spec = v.load_benchmark_spec(bench, e["benchmark"])
            assert "region" in e or "bbox" in e, e["name"]
            if "region" in e:
                assert e["region"] in spec.regions, e["name"]
        if "bbox" in e:
            w, s, east, n = e["bbox"]
            assert w < east and s < n, e["name"]
        if "local_dem" in e:
            assert e["local_dem"] in local, e["name"]


def test_standalone_benchmarks_exist_in_catalog() -> None:
    cfg = _config()
    bench = _benchmarks(cfg)
    for key, script in rv.STANDALONE_SCORERS.items():
        v.load_benchmark_spec(bench, key)
        assert (REPO / "validation" / script).exists()


def test_every_diagnostic_runs_in_a_known_case() -> None:
    cfg = _config()
    bench = _benchmarks(cfg)
    known = {c.lower() for c in v.coastal_benchmark_countries(bench)} | {rv.ENGLAND, rv.SF_BAY}
    cases = {e["name"]: rv.diagnostic_case(e, bench) for e in cfg["validation"]["diagnostics"]}
    assert set(cases.values()) <= known
    assert cases["england_thames"] == rv.ENGLAND and cases["severn_estuary"] == "gbr" and cases["sf_bay"] == rv.SF_BAY


def test_diagnostic_args_prefer_bbox_and_pass_sf_bay_flag() -> None:
    args = rv._diagnostic_args({"name": "x", "benchmark": "b", "bbox": [0, 1, 2, 3], "return_period": "RP250"})
    assert args[:2] == ["--benchmark-key", "b"] and args[2:7] == ["--bbox", "0", "1", "2", "3"]
    assert "--resolution-arcsec" not in args
    sf = rv._diagnostic_args({"name": "sf_bay", "benchmark": "sf_bay", "return_period": "RP100",
                              "resolution_arcsec": 3})
    assert sf[0] == "--sf-bay" and "--region" not in sf and sf[-2:] == ["--resolution-arcsec", "3"]


def test_collect_figures_copies_only_new_figures_with_captions(tmp_path) -> None:
    src, dest = tmp_path / "validation", tmp_path / "figures" / "validation"
    (src / "GBR").mkdir(parents=True)
    old, new = src / "GBR" / "old.png", src / "GBR" / "new.png"
    for p in (old, new, new.with_suffix(".txt"), src / "GBR" / "metrics.csv"):
        p.write_text("x")
    since = time.time() - 10
    os.utime(old, (since - 100, since - 100))
    copied = rv.collect_figures(src, dest, since)
    assert copied == [dest / "GBR" / "new.png"]
    assert (dest / "GBR" / "new.txt").exists() and not (dest / "GBR" / "metrics.csv").exists()
