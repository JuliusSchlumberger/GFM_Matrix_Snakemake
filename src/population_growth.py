"""SSP population growth factors per (SSP, ISO-3, year) from IIASA-WiC projections.

Factors are cumulative relative to the 2020 baseline (2020 = 1.0; 1.15 = +15 %).
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import warnings

logger = logging.getLogger(__name__)

GROWTH_COLUMN = "population_growth"
GROWTH_SSP = "ssp"
GROWTH_CONSTANT = "constant_2020"


# Countries absent from or named differently in Natural Earth lowres.
_NAME_TO_ISO_OVERRIDES: dict[str, str] = {
    "Antigua and Barbuda":           "ATG",
    "Aruba":                         "ABW",
    "Bahrain":                       "BHR",
    "Barbados":                      "BRB",
    "Bosnia and Herzegovina":        "BIH",
    "Brunei Darussalam":             "BRN",
    "Cabo Verde":                    "CPV",
    "Central African Republic":      "CAF",
    "Comoros":                       "COM",
    "Curaçao":                       "CUW",
    "Curacao":                       "CUW",
    "Democratic Republic of the Congo": "COD",
    "Dominican Republic":            "DOM",
    "Equatorial Guinea":             "GNQ",
    "Eswatini":                      "SWZ",
    "French Guiana":                 "GUF",
    "French Polynesia":              "PYF",
    "Grenada":                       "GRD",
    "Guadeloupe":                    "GLP",
    "Guam":                          "GUM",
    "Hong Kong":                     "HKG",
    "Kiribati":                      "KIR",
    "Kosovo":                        "XKO",
    "Macao":                         "MAC",
    "Maldives":                      "MDV",
    "Malta":                         "MLT",
    "Martinique":                    "MTQ",
    "Mauritius":                     "MUS",
    "Mayotte":                       "MYT",
    "Micronesia":                    "FSM",
    "Russian Federation":            "RUS",
    "Réunion":                       "REU",
    "Reunion":                       "REU",
    "Saint Lucia":                   "LCA",
    "Saint Vincent and the Grenadines": "VCT",
    "Samoa":                         "WSM",
    "Sao Tome and Principe":         "STP",
    "Seychelles":                    "SYC",
    "Singapore":                     "SGP",
    "Solomon Islands":               "SLB",
    "South Sudan":                   "SSD",
    "Tonga":                         "TON",
    "United States":                 "USA",
    "United States Virgin Islands":  "VIR",
    "Viet Nam":                      "VNM",
    "Vietnam":                       "VNM",
    "Western Sahara":                "ESH",
}


def _build_name_to_iso() -> dict[str, str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    ne_map = {
        row["name"].strip(): row["iso_a3"].strip()
        for _, row in world.iterrows()
        if pd.notna(row["iso_a3"]) and str(row["iso_a3"]).strip() not in ("-99", "")
    }
    ne_map.update(_NAME_TO_ISO_OVERRIDES)
    return ne_map


def load_ssp_growth_factors(
    xlsx_path: str | Path,
    scenario_sheet: str = "SSP_scenarios",
    baseline_sheet: str = "historical_data_SSP",
    base_year: int = 2020,
) -> pd.DataFrame:
    """Load SSP growth factors as a DataFrame indexed (scenario, ISO), year columns.

    factor = population(SSP, country, year) / population(country, base_year), from
    the raw projections (2025-2100, million people) in `scenario_sheet` and the
    base-year population in `baseline_sheet`. The workbook's `growth_factors` sheet
    is not used: its lookup copied SSP1 into every SSP. Countries without an ISO-3
    match or base-year population are dropped with a warning; two country names of one
    (scenario, ISO) raise.
    """
    xlsx_path = Path(xlsx_path)
    # Row 0 of both sheets is an Excel-table header ("Column1", ...); the real header is row 1.
    proj = pd.read_excel(xlsx_path, sheet_name=scenario_sheet, header=1)
    hist = pd.read_excel(xlsx_path, sheet_name=baseline_sheet, header=1)

    year_cols = sorted(int(c) for c in proj.columns
                       if isinstance(c, (int, float)) and c > base_year and proj[c].notna().any())
    base_pop = hist.drop_duplicates("region").set_index(hist["region"].astype(str).str.strip())[base_year]

    name_to_iso = _build_name_to_iso()

    records = []
    unmatched, no_base = [], []
    for _, row in proj.iterrows():
        country_name = str(row["region"]).strip()
        iso = name_to_iso.get(country_name)
        if iso is None:
            unmatched.append(country_name)
            continue
        pop0 = base_pop.get(country_name, np.nan)
        if not np.isfinite(pop0) or pop0 <= 0:
            no_base.append(country_name)
            continue
        vals = {base_year: 1.0, **{yr: float(row[yr]) / pop0 for yr in year_cols}}
        vals["scenario"] = str(row["scenario"]).strip()
        vals["ISO"] = iso
        records.append(vals)

    for names, what in ((unmatched, "could not be mapped to ISO-3"), (no_base, f"have no {base_year} population")):
        if names:
            unique = sorted(set(names))
            logger.warning("population_growth: %d country name(s) %s and were skipped:\n  %s",
                           len(unique), what, "\n  ".join(unique))

    df = pd.DataFrame(records)
    df = df.set_index(["scenario", "ISO"])
    df.columns = [int(c) for c in df.columns]
    df = df[sorted(df.columns)].sort_index()
    if not df.index.is_unique:
        raise ValueError(f"{xlsx_path}: several country names map to the same (scenario, ISO)")
    return df


def isos_without_growth_factor(growth_df: pd.DataFrame, ssps: list[str], isos) -> list[str]:
    """Return the sorted `isos` missing from the growth table under any of `ssps`.

    interpolate_growth_factor gives them its default 1.0: population constant at the 2020 level.
    """
    scenarios = growth_df.index.get_level_values("scenario")
    have = {ssp: set(growth_df.index[scenarios == ssp].get_level_values("ISO")) for ssp in ssps}
    return sorted({iso for iso in isos for ssp in ssps if iso not in have[ssp]})


def growth_basis(growth_df: pd.DataFrame, ssp: str, isos) -> str:
    """Say which population path the `isos` of one table row follow under `ssp`.

    "ssp": all follow the projection; "constant_2020": none does, so any change is sea-level rise
    alone; otherwise "ssp, constant_2020 for <n> of <m>" (a continent with members without one).
    """
    isos = list(isos)
    n_constant = len(isos_without_growth_factor(growth_df, [ssp], isos))
    if n_constant == 0:
        return GROWTH_SSP
    return GROWTH_CONSTANT if n_constant == len(isos) else f"{GROWTH_SSP}, {GROWTH_CONSTANT} for {n_constant} of {len(isos)}"


def write_growth_coverage(growth_df: pd.DataFrame, ssps: list[str], isos, path: Path) -> None:
    """Write one row per ISO and SSP with its growth_basis."""
    rows = [(iso, ssp, growth_basis(growth_df, ssp, [iso])) for iso in sorted(set(isos)) for ssp in ssps]
    pd.DataFrame(rows, columns=["ISO", "ssp", GROWTH_COLUMN]).to_csv(path, index=False)


def constant_population_note(growth_df: pd.DataFrame, ssps: list[str], isos, names: dict[str, str]) -> list[str]:
    """Return the caption line naming the plotted `isos` without a projection, or no line."""
    constant = isos_without_growth_factor(growth_df, ssps, isos)
    if not constant:
        return []
    return ["No SSP population projection, population held at its 2020 value: "
            + ", ".join(sorted(names.get(iso, iso) for iso in constant)) + "."]


def interpolate_growth_factor(
    growth_df: pd.DataFrame,
    ssp: str,
    iso: str,
    year: int,
    default: float = 1.0,
) -> float:
    """Linearly interpolate the growth factor for (SSP, ISO, year) on the 5-year grid.

    Returns `default` if the (SSP, ISO) pair is not in the table. A year outside
    the available range is clamped to the first / last tabulated value.
    """
    try:
        row = growth_df.loc[(ssp, iso)]
    except KeyError:
        return default

    years = np.array(sorted(row.index.astype(int)))
    values = row[years].to_numpy(dtype=float)
    if year <= years[0]:
        return float(values[0])
    if year >= years[-1]:
        return float(values[-1])
    return float(np.interp(year, years, values))
