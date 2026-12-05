"""A tile's DEM source and its settings: defaults for deltadtm only, a manifest covers every tile."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config_utils import dem_source_by_tile, dem_source_meta  # noqa: E402

LOCAL_CATALOG = REPO / "snakemake_workflow" / "config" / "data_catalog_local_input.yml"


def _catalog(entries: dict[str, dict]) -> SimpleNamespace:
    return SimpleNamespace(get_source=lambda name: SimpleNamespace(meta=entries[name]))


def test_deltadtm_takes_the_default_it_does_not_declare() -> None:
    catalog = _catalog({"deltadtm": {"category": "topography"}})
    assert dem_source_meta(catalog, "deltadtm", "native_datum", "egm2008", "/data") == "egm2008"


def test_a_local_source_without_native_datum_raises() -> None:
    catalog = _catalog({"local_dem": {"pixel_size_m": 2}})
    with pytest.raises(KeyError, match="local_dem.*native_datum"):
        dem_source_meta(catalog, "local_dem", "native_datum", "egm2008", "/data")


def test_an_optional_key_left_out_is_none_and_a_declared_one_is_root_expanded() -> None:
    catalog = _catalog({"local_dem": {"hybrid_grid_raster_path": "{root}/grids/shift.tif"}})
    assert dem_source_meta(catalog, "local_dem", "flat_fill_value", None, "/data") is None
    assert dem_source_meta(catalog, "local_dem", "hybrid_grid_raster_path", None, "/data") == "/data/grids/shift.tif"


def test_every_local_dem_source_declares_its_datum_and_pixel_size() -> None:
    entries = yaml.safe_load(LOCAL_CATALOG.read_text(encoding="utf-8"))
    dems = {name: entry["meta"] for name, entry in entries.items() if entry["meta"]["category"] == "topography"}
    assert dems
    catalog = _catalog(dems)
    for name in dems:
        assert dem_source_meta(catalog, name, "native_datum", "egm2008", "/data")
        assert dem_source_meta(catalog, name, "pixel_size_m", 30.0, "/data") > 0


def test_no_manifest_maps_no_tile() -> None:
    assert dem_source_by_tile({"simulation": {"dem_source_manifest": None}}, [1, 2]) == {}


def test_a_manifest_that_leaves_out_a_tile_raises(tmp_path: Path) -> None:
    manifest = tmp_path / "dem_source_manifest.csv"
    manifest.write_text("tile_id,dem_source\n1,england_lidar_dem\n2,england_lidar_dem\n")
    config = {"simulation": {"dem_source_manifest": str(manifest)}}
    assert dem_source_by_tile(config, [1, 2]) == {1: "england_lidar_dem", 2: "england_lidar_dem"}
    with pytest.raises(ValueError, match=r"1 tile\(s\), e.g. \[3\]"):
        dem_source_by_tile(config, [1, 2, 3])
