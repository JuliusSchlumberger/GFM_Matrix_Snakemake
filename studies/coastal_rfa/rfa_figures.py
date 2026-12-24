"""Figure helpers of the coastal RFA review: global maps of 1-degree medians, sizes, captions."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, apply_style, panel_letters, save_figure, write_caption,
)

MAP_PROJ = ccrs.EqualEarth()
PC = ccrs.PlateCarree()
DIFF_CMAP = "RdBu_r"
SEQ_CMAP = "viridis"
# One colour per dataset across every figure of the review (Okabe-Ito).
DATASET_STYLES = {
    "RFA v2": {"color": "#0072B2", "ls": "-", "marker": "o"},
    "Production": {"color": "#D55E00", "ls": "--", "marker": "s"},
    "COAST-RP": {"color": "#009E73", "ls": ":", "marker": "^"},
    "COAST-RP TC": {"color": "#CC79A7", "ls": "-.", "marker": "D"},
}
CRS_NOTE = "Maps: Equal Earth projection (EPSG:8857); each dot is a 1° x 1° cell."

__all__ = ["DOUBLE_COLUMN_MM", "LAND_COLOR", "apply_style", "cfeature", "panel_letters", "save_figure", "write_caption", "plt"]


def figure(height_mm: float, ncols: int = 1, nrows: int = 1, map_panels: bool = False, **kw):
    size = (DOUBLE_COLUMN_MM / MM_PER_INCH, height_mm / MM_PER_INCH)
    if map_panels:
        return plt.subplots(nrows, ncols, figsize=size, subplot_kw={"projection": MAP_PROJ}, **kw)
    return plt.subplots(nrows, ncols, figsize=size, **kw)


def cell_medians(lon, lat, values, cell_deg: float = 1.0, stat: str = "median") -> pd.DataFrame:
    """`stat` (median or mean) of `values` per cell_deg cell, at the cell centre, as column "median"; NaN left out."""
    df = pd.DataFrame({"lon": lon, "lat": lat, "v": values}).dropna()
    df["cx"] = (np.floor(df.lon / cell_deg) + 0.5) * cell_deg
    df["cy"] = (np.floor(df.lat / cell_deg) + 0.5) * cell_deg
    out = df.groupby(["cx", "cy"]).v.agg([stat, "size"]).reset_index()
    return out.rename(columns={stat: "median"})


def global_map(ax, lon, lat, values, breaks, cmap: str, extend: str = "both", high_on_top: bool = True,
               label: str = "", cbar: bool = True, s: float = 2.0, stat: str = "median", ticks=None,
               cell_deg: float = 1.0):
    """`stat` of `values` per cell_deg cell on an Equal Earth map, high |values| drawn last; returns the scatter."""
    cells = cell_medians(lon, lat, values, cell_deg=cell_deg, stat=stat)
    order = np.argsort(np.abs(cells["median"].to_numpy()) if high_on_top else np.arange(len(cells)))
    cells = cells.iloc[order]
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.2, color="0.45")
    norm = BoundaryNorm(breaks, plt.get_cmap(cmap).N, extend=extend)
    sc = ax.scatter(cells.cx, cells.cy, c=cells["median"], s=s, cmap=cmap, norm=norm, transform=PC, linewidths=0,
                    rasterized=True, zorder=2)
    ax.set_ylim(*ax.get_ylim())
    if cbar:
        cb = plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, extend=extend, shrink=0.7)
        cb.set_label(label)
        if ticks is not None:
            cb.set_ticks(ticks)
    return sc


def binned_median(x, y, bins) -> pd.DataFrame:
    """Median and 25-75 % range of y in bins of x."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    df["bin"] = pd.cut(df.x, bins)
    g = df.groupby("bin", observed=True).y
    out = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "n": g.size()})
    out["x"] = [iv.mid for iv in out.index]
    return out.reset_index(drop=True)
