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
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, LAND_COLOR, apply_style, panel_letters, save_figure, write_caption,
)

MAP_PROJ = ccrs.EqualEarth()
PC = ccrs.PlateCarree()
DIFF_CMAP = "RdBu_r"
SEQ_CMAP = "viridis"
# One colour per dataset across every figure of the review (Okabe-Ito).
DATASET_STYLES = {
    "Collings et al.": {"color": "#0072B2", "ls": "-", "marker": "o"},
    "GFM-ST": {"color": "#D55E00", "ls": "--", "marker": "s"},
    "Dullaart et al.": {"color": "#009E73", "ls": ":", "marker": "^"},
}
COUNT_BREAKS = [1, 10, 100, 1000, 10000, 1e12]  # last edge: open upper class
COUNT_CMAP = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.3, 1.0, len(COUNT_BREAKS) - 1)))
COUNT_NORM = BoundaryNorm(COUNT_BREAKS, COUNT_CMAP.N)
HEX_GRIDSIZE = 45
FIT_COLOR = "k"
ONE_TO_ONE_COLOR = "0.55"

__all__ = ["DOUBLE_COLUMN_MM", "LAND_COLOR", "apply_style", "cfeature", "panel_letters", "save_figure", "write_caption", "plt"]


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


def fit_stats(x, y) -> dict:
    """Pearson r, Spearman rho and the least-squares line y = intercept + slope * x over the finite pairs.

    NaN statistics with fewer than two pairs.
    """
    df = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    if len(df) < 2:
        return {"n": len(df), "pearson_r": np.nan, "spearman_rho": np.nan, "slope": np.nan, "intercept_m": np.nan}
    slope, intercept = np.polyfit(df.x, df.y, 1)
    return {"n": len(df), "pearson_r": df.x.corr(df.y), "spearman_rho": df.x.corr(df.y, method="spearman"),
            "slope": slope, "intercept_m": intercept}


def level_limits(*values) -> tuple[float, float]:
    """Axis limits from min(0, lowest) to the highest finite value of all arrays, rounded out to 1 m."""
    v = np.concatenate([np.asarray(a, float).ravel() for a in values])
    v = v[np.isfinite(v)]
    return min(0.0, float(np.floor(v.min()))), float(np.ceil(v.max()))


def density_panel(ax, x, y, xlim: tuple[float, float], ylim: tuple[float, float], stats: dict):
    """Hexagon-binned counts of (x, y) in COUNT_BREAKS classes, the 1:1 line and the fit line of `stats`."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    hb = ax.hexbin(x[ok], y[ok], gridsize=HEX_GRIDSIZE, extent=(*xlim, *ylim), mincnt=1, cmap=COUNT_CMAP,
                   norm=COUNT_NORM, linewidths=0, rasterized=True, zorder=1)
    one = [max(xlim[0], ylim[0]), min(xlim[1], ylim[1])]
    ax.plot(one, one, color=ONE_TO_ONE_COLOR, ls="--", lw=0.8, zorder=2)
    ax.plot(xlim, [stats["intercept_m"] + stats["slope"] * v for v in xlim], color=FIT_COLOR, lw=1.0, zorder=3)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim[0], ylim[1] + 0.12 * (ylim[1] - ylim[0]))  # headroom for the r and rho text
    ax.text(0.97, 0.97, f"r = {stats['pearson_r']:.2f}, ρ = {stats['spearman_rho']:.2f}".replace("-", "−"),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5, zorder=4)
    return hb


def count_classes_note(points: str) -> str:
    """Caption text for the COUNT_BREAKS classes of density_panel."""
    edges = [int(b) for b in COUNT_BREAKS[:-1]]
    parts = [f"{lo:,}–{hi - 1:,}" for lo, hi in zip(edges[:-1], edges[1:])] + [f"{edges[-1]:,} or more"]
    return f"{points} per hexagon bin in {len(parts)} classes, light to dark: " + ", ".join(parts)
