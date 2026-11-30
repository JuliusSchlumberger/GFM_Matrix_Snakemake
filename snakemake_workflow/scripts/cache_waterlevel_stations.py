"""Cache one scenario's global water-level stations as a pre-parsed GeoPackage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from boundaries import (  # noqa: E402
    check_scenario_mdt,
    check_scenario_source,
    load_waterlevel_stations,
    mdt_converted,
)
from config_utils import retry_transient_io  # noqa: E402

bc_cfg = snakemake.params.bc_cfg  # noqa: F821
return_period = snakemake.wildcards.return_period  # noqa: F821
waterlevel_name = snakemake.wildcards.waterlevel_name  # noqa: F821

nc_filename = bc_cfg["nc_filename_template"].format(
    return_period=return_period, waterlevel_name=waterlevel_name
)
variable = bc_cfg["nc_variable_template"].format(
    return_period=return_period, waterlevel_name=waterlevel_name
)
nc_path = Path(bc_cfg["waterlevel_nc_dir"]) / nc_filename
check_scenario_source(bc_cfg["waterlevel_nc_dir"], bc_cfg["storm_tide_source"])
check_scenario_mdt(bc_cfg["waterlevel_nc_dir"], mdt_converted(snakemake.config))  # noqa: F821

stations = load_waterlevel_stations(
    nc_path,
    variable=variable,
    x_var=bc_cfg["station_x_var"],
    y_var=bc_cfg["station_y_var"],
    column_name=waterlevel_name,
)

out_path = Path(snakemake.output.stations_cache)  # noqa: F821
retry_transient_io(out_path.parent.mkdir, parents=True, exist_ok=True)
retry_transient_io(stations.to_file, out_path, driver="GPKG")
