"""Draw per-country values on global maps as coastlines: colour and width encode two values.

Coastlines are Natural Earth 10m map subunits (downloaded by cartopy on first use) with land
borders removed, cached as a GeoPackage by `cached_coastlines`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from shapely.ops import unary_union

from figure_style import INK, LAND_COLOR

log = logging.getLogger(__name__)

EQUAL_EARTH = "+proj=eqearth +datum=WGS84 +units=m"
LAT_RANGE_DEG = (-60.0, 85.0)
COASTLINE_CACHE_NAME = "country_coastlines_ne10m_simplified.gpkg"

# Natural Earth codes for units the exposure tables (WRI geogunit / FLOPROS ISO) name differently.
NE_TO_EXPOSURE_ISO = {"CYN": "XNC", "ESB": "XAD", "WSB": "XAD", "SOL": "SOM"}
# A coast segment within this distance of a neighbouring country is a land border: Natural Earth
# neighbours do not share vertices exactly.
BORDER_BUFFER_DEG = 0.02
# At 90 mm for 360 degrees, 1 mm is ~4 degrees: finer coast detail only thickens the line.
SIMPLIFY_DEG = 0.25

# Absolute people per year, shared by every coastline map so widths read the same across figures.
ABSOLUTE_BREAKS = [0, 1e3, 1e4, 1e5, 1e6, np.inf]
ABSOLUTE_LABELS = ["< 1k", "1k–10k", "10k–100k", "100k–1M", "≥ 1M"]
ABSOLUTE_WIDTHS_PT = [0.3, 0.6, 1.0, 1.6, 2.4]
# Single-hue ramps start above white so the lightest class stays visible against the white
# ocean and grey land.
CMAP_RANGE = (0.3, 1.0)


def load_country_units() -> gpd.GeoDataFrame:
    """Load Natural Earth 10m map subunits with the exposure tables' ISO code, Antarctica dropped."""
    import cartopy.io.shapereader as shpreader

    path = shpreader.natural_earth(resolution="10m", category="cultural", name="admin_0_map_subunits")
    units = gpd.read_file(path)
    iso = units["ISO_A3_EH"].where(units["ISO_A3_EH"] != "-99", units["ADM0_A3"]).replace(NE_TO_EXPOSURE_ISO)
    units = gpd.GeoDataFrame({"ISO": iso}, geometry=units.geometry.make_valid(), crs="EPSG:4326")
    return units[units["ISO"] != "ATA"]


def country_coastlines(units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return each country's boundary minus its land borders as single LineStrings, in degrees.

    Lake shores inside a country's polygon are not part of its boundary; an enclosed sea split
    between countries (Caspian) is, so it counts as coast.
    """
    countries = units.dissolve(by="ISO", as_index=False)
    candidates = countries.sindex
    coasts = []
    for i, geom in enumerate(countries.geometry):
        coast = geom.boundary
        near = [j for j in candidates.query(geom.buffer(BORDER_BUFFER_DEG)) if j != i]
        if near:
            neighbours = unary_union(countries.geometry.iloc[near].values).buffer(BORDER_BUFFER_DEG)
            coast = coast.difference(neighbours)
        coasts.append(coast.simplify(SIMPLIFY_DEG))
    out = gpd.GeoDataFrame({"ISO": countries["ISO"]}, geometry=coasts, crs=units.crs)
    out = out[~out.geometry.is_empty].explode(index_parts=False, ignore_index=True)
    return out[out.geom_type == "LineString"]


def cached_coastlines(cache: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (land polygons, coastlines) per ISO in degrees, built once into `cache`."""
    if cache.exists():
        return gpd.read_file(cache, layer="land"), gpd.read_file(cache, layer="coast")
    log.info("Building country coastlines from Natural Earth (one-time) ...")
    units = load_country_units()
    land = units.dissolve(by="ISO", as_index=False)[["ISO", "geometry"]]
    land["geometry"] = land.geometry.simplify(SIMPLIFY_DEG)
    coasts = country_coastlines(units)
    land.to_file(cache, layer="land", driver="GPKG")
    coasts.to_file(cache, layer="coast", driver="GPKG")
    return land, coasts


def class_index(values: pd.Series, breaks: list[float]) -> np.ndarray:
    """Return the 0-based class of each value between consecutive `breaks`; ends are open."""
    return np.clip(np.digitize(values.to_numpy(), breaks[1:-1], right=False), 0, len(breaks) - 2)


def single_hue_classes(name: str, n: int) -> ListedColormap:
    """Return `n` discrete colours from the matplotlib ramp `name` over CMAP_RANGE."""
    ramp = matplotlib.colormaps[name]
    return ListedColormap([ramp(x) for x in np.linspace(*CMAP_RANGE, n)])


def map_window(land: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax) of the global map in `land`'s CRS, cut to LAT_RANGE_DEG."""
    xmin, _, xmax, _ = land.total_bounds
    lat_window = gpd.GeoSeries.from_xy([0, 0], list(LAT_RANGE_DEG), crs="EPSG:4326").to_crs(land.crs)
    return xmin, xmax, lat_window.y.min(), lat_window.y.max()


def draw_coast_map(
    ax: plt.Axes, land: gpd.GeoDataFrame, coasts: gpd.GeoDataFrame, values: pd.DataFrame,
    colour_by: str, width_by: str, cmap: ListedColormap, norm: BoundaryNorm,
    window: tuple[float, float, float, float],
) -> None:
    """Draw land and each country's coastline coloured by `colour_by`, sized by `width_by`.

    `values` is indexed by ISO; countries missing from it get no line. Wider lines are drawn on top.
    """
    land.plot(ax=ax, color=LAND_COLOR, edgecolor="none", zorder=0)
    lines = coasts.merge(values, left_on="ISO", right_index=True).sort_values(width_by, kind="stable")
    colours = cmap(norm(lines[colour_by].to_numpy()))
    widths = np.asarray(ABSOLUTE_WIDTHS_PT)[class_index(lines[width_by], ABSOLUTE_BREAKS)]
    ax.add_collection(LineCollection([np.asarray(g.coords) for g in lines.geometry], colors=colours,
                                     linewidths=widths, capstyle="round", joinstyle="round", zorder=1))
    xmin, xmax, ymin, ymax = window
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()


def add_width_legend(fig: plt.Figure, title: str, ncol: int = len(ABSOLUTE_WIDTHS_PT), **legend_kwargs) -> None:
    """Add the frameless line-width legend of ABSOLUTE_BREAKS to `fig`."""
    handles = [Line2D([], [], color=INK, linewidth=w, solid_capstyle="round") for w in ABSOLUTE_WIDTHS_PT]
    fig.legend(handles, ABSOLUTE_LABELS, ncol=ncol, frameon=False, handlelength=1.8,
               columnspacing=1.0, title=title, title_fontsize=8, **legend_kwargs)


def coastless_countries(isos: pd.Index, coasts: gpd.GeoDataFrame) -> list[str]:
    """Return the ISOs in `isos` without a coastline, in `isos` order."""
    drawn = set(coasts["ISO"])
    return [iso for iso in isos if iso not in drawn]
