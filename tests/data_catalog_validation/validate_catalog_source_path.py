"""Catalog entries resolve under paths.root, the same with and without hydromt; a later catalog wins."""

import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config_utils import catalog_source_path, get_data_catalog  # noqa: E402

GFM_CATALOG = "snakemake_workflow/config/data_catalog_gfm.yml"
# Every raw input the storm-tide product, and the coast_rp storm-tide source, read through the catalog.
STORM_TIDE_INPUTS = ("coast_rp", "coast_hg", "fes2014_ocean_tide", "fes2022_ocean_tide", "gesla", "gtsm_era5_surge",
                     "ibtracs", "land_polygons")


def test_every_storm_tide_input_resolves_under_the_root_as_hydromt_resolves_it(tmp_path: Path) -> None:
    config = {"paths": {"root": str(tmp_path), "hydromt_data_catalog": GFM_CATALOG}}
    catalog = get_data_catalog(REPO / GFM_CATALOG, root=tmp_path)
    for name in STORM_TIDE_INPUTS:
        path = catalog_source_path(config, name)
        assert tmp_path in path.parents, name
        assert Path(catalog.get_source(name).path) == path, name


def test_a_later_catalog_wins_and_a_missing_entry_fails(tmp_path: Path) -> None:
    first, second = tmp_path / "a.yml", tmp_path / "b.yml"
    first.write_text(yaml.safe_dump({"x": {"path": "inputs/a.nc"}, "y": {"path": "inputs/y.nc"}}))
    second.write_text(yaml.safe_dump({"x": {"path": "inputs/b.nc"}}))
    config = {"paths": {"root": "/r", "hydromt_data_catalog": [str(first), str(second)]}}
    assert catalog_source_path(config, "x") == Path("/r/inputs/b.nc")
    assert catalog_source_path(config, "y") == Path("/r/inputs/y.nc")
    with pytest.raises(KeyError, match="'z'"):
        catalog_source_path(config, "z")


def test_load_data_catalog_takes_one_catalog_or_a_list(tmp_path: Path) -> None:
    from config_utils import load_data_catalog

    entry = {"data_type": "RasterDataset", "driver": "raster"}
    first, second = tmp_path / "a.yml", tmp_path / "b.yml"
    first.write_text(yaml.safe_dump({"x": {**entry, "path": "inputs/a.tif"}, "y": {**entry, "path": "inputs/y.tif"}}))
    second.write_text(yaml.safe_dump({"x": {**entry, "path": "inputs/b.tif"}}))
    root = tmp_path / "root"
    single = load_data_catalog({"paths": {"root": str(root), "hydromt_data_catalog": str(first)}})
    layered = load_data_catalog({"paths": {"root": str(root), "hydromt_data_catalog": [str(first), str(second)]}})
    assert Path(single.get_source("x").path) == root / "inputs" / "a.tif"
    assert Path(layered.get_source("x").path) == root / "inputs" / "b.tif"
    assert Path(layered.get_source("y").path) == root / "inputs" / "y.tif"
