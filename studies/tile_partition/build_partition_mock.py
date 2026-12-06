"""Mock a partition of the tile grid without overlaps; entry point `main()`.

Reads the tile build's per-phase GeoPackages (preparation/build_tile_manifest.py): the split pieces
(01_domains_presplit), the merged domains (02_domains_merged) and the final grid (04_tile_grid_final).
Each final tile owns its pieces' cells; a cell inside pieces of several tiles (forced-cut overlaps,
merged bounding boxes) goes to the piece it lies deepest in, which cuts a symmetric overlap at its
middle. Each tile adds a sea margin of --margin-km into cells no tile owns; its rectangle is the
bounding box of both. Writes tile_partition_mock.gpkg (layers owned, margin, rectangles, edges,
current), tile_partition_tiles.csv, tile_partition_summary.csv and quick-look maps to --out-dir.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import shapely
from affine import Affine
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import box, shape

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from earth import KM_PER_DEG  # noqa: E402

RES_DEG = 0.005  # mock grid, ~500 m like the tile build's coarse grid (tile_generation.coarse_resolution_m)
NATIVE_PER_DEG = 3600  # DeltaDTM's 1 arcsec cells per degree
NATIVE_PER_CELL = round(RES_DEG * NATIVE_PER_DEG) ** 2
EQUAL_AREA_CRS = "EPSG:6933"
PHASE_FILES = {"pieces": "01_domains_presplit.gpkg", "domains": "02_domains_merged.gpkg",
               "tiles": "04_tile_grid_final.gpkg"}
REGIONS = {  # lon/lat bounds of the quick-look maps
    "netherlands": (2.5, 50.5, 8.0, 54.0),
    "bangladesh": (87.5, 20.5, 93.0, 25.5),
    "mississippi": (-93.0, 28.5, -88.5, 31.5),
    "chao_phraya": (99.5, 12.5, 101.5, 15.0),
    "lena": (122.0, 71.0, 132.0, 74.0),
}
TILE_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000")
MARGIN_COLOR = "#08306b"
EDGE_COLOR = "#d7191c"


def match_tiles(domains: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame, tol_deg: float = 1e-6) -> np.ndarray:
    """Return each merged domain's final tile_id, -1 for none (dropped as unreachable).

    A final tile is its domain grown by the hop-0 sea pad on every side, or the domain itself: same
    component, same bbox centre, the tile containing the domain.
    """
    d, t = domains.geometry.bounds.to_numpy(), tiles.geometry.bounds.to_numpy()
    d_centre = (d[:, :2] + d[:, 2:]) / 2
    t_centre = (t[:, :2] + t[:, 2:]) / 2
    by_component = tiles.groupby("component_id").indices
    out = np.full(len(domains), -1, dtype=np.int64)
    for i, component in enumerate(domains["component_id"].to_numpy()):
        for j in by_component.get(component, ()):
            same_centre = np.abs(d_centre[i] - t_centre[j]).max() < tol_deg
            contained = (t[j, :2] <= d[i, :2] + tol_deg).all() and (t[j, 2:] >= d[i, 2:] - tol_deg).all()
            if same_centre and contained:
                out[i] = int(tiles["tile_id"].iloc[j])
                break
    matched = out[out >= 0]
    if len(np.unique(matched)) != len(matched):
        raise ValueError("a final tile matches more than one merged domain")
    return out


def assign_pieces(pieces: gpd.GeoDataFrame, domains: gpd.GeoDataFrame, tol_deg: float = 1e-6) -> np.ndarray:
    """Return each piece's merged domain (row index): the smallest one of its component containing it, else -1."""
    p, d = pieces.geometry.bounds.to_numpy(), domains.geometry.bounds.to_numpy()
    d_area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    by_component = domains.groupby("component_id").indices
    out = np.full(len(pieces), -1, dtype=np.int64)
    for i, component in enumerate(pieces["component_id"].to_numpy()):
        idx = np.asarray(by_component.get(component, ()), dtype=np.int64)
        if not len(idx):
            continue
        inside = ((d[idx, :2] <= p[i, :2] + tol_deg) & (d[idx, 2:] >= p[i, 2:] - tol_deg)).all(axis=1)
        if inside.any():
            candidates = idx[inside]
            out[i] = candidates[np.argmin(d_area[candidates])]
    return out


def box_clusters(bounds: np.ndarray, tol_deg: float) -> np.ndarray:
    """Return a cluster label per box: boxes that overlap or touch (within `tol_deg`) share one."""
    grown = [box(x0 - tol_deg, y0 - tol_deg, x1 + tol_deg, y1 + tol_deg) for x0, y0, x1, y1 in bounds]
    left, right = STRtree(grown).query(grown, predicate="intersects")
    parent = np.arange(len(bounds))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(left, right):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(len(bounds))])


def covered_edges(bounds: np.ndarray) -> np.ndarray:
    """Return (n, 4) flags: which edges (left, bottom, right, top) of each box another box reaches across."""
    x0, y0, x1, y1 = (bounds[:, k] for k in range(4))
    span_y = (np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])) > 0
    span_x = (np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])) > 0
    np.fill_diagonal(span_x, False)
    np.fill_diagonal(span_y, False)
    left = ((x0[None, :] < x0[:, None]) & (x1[None, :] > x0[:, None]) & span_y).any(axis=1)
    right = ((x0[None, :] < x1[:, None]) & (x1[None, :] > x1[:, None]) & span_y).any(axis=1)
    bottom = ((y0[None, :] < y0[:, None]) & (y1[None, :] > y0[:, None]) & span_x).any(axis=1)
    top = ((y0[None, :] < y1[:, None]) & (y1[None, :] > y1[:, None]) & span_x).any(axis=1)
    return np.column_stack([left, bottom, right, top])


def owner_raster(bounds: np.ndarray, owners: np.ndarray, x0: float, y1: float, nx: int, ny: int,
                 res_deg: float = RES_DEG) -> np.ndarray:
    """Return the window's owner raster: per cell, the owner of the box it lies deepest in, -1 outside all.

    Depth is the distance (km, east-west scaled by cos(latitude)) from the cell centre to the nearest
    edge of the box that another box reaches across (`covered_edges`); infinite for a box no other
    box crosses. So the overlap band of two boxes splits at its middle along its whole length, and a
    box inside another one cedes its cells to it.
    """
    lon = x0 + (np.arange(nx) + 0.5) * res_deg
    lat = y1 - (np.arange(ny) + 0.5) * res_deg
    coslat = np.cos(np.deg2rad(lat))
    covered = covered_edges(bounds)
    best = np.full((ny, nx), -np.inf, dtype=np.float32)
    out = np.full((ny, nx), -1, dtype=np.int32)
    for (bx0, by0, bx1, by1), owner, cov in zip(bounds, owners, covered):
        c0 = max(0, int(np.ceil((bx0 - x0) / res_deg - 0.5)))
        c1 = min(nx, int(np.floor((bx1 - x0) / res_deg - 0.5)) + 1)
        r0 = max(0, int(np.ceil((y1 - by1) / res_deg - 0.5)))
        r1 = min(ny, int(np.floor((y1 - by0) / res_deg - 0.5)) + 1)
        if c0 >= c1 or r0 >= r1:
            continue
        far = np.inf
        dx = np.minimum(lon[c0:c1] - bx0 if cov[0] else far, bx1 - lon[c0:c1] if cov[2] else far)
        dy = np.minimum(lat[r0:r1] - by0 if cov[1] else far, by1 - lat[r0:r1] if cov[3] else far)
        dx = np.broadcast_to(np.asarray(dx, dtype=np.float64), (c1 - c0,))
        dy = np.broadcast_to(np.asarray(dy, dtype=np.float64), (r1 - r0,))
        depth = np.minimum(dy[:, None] * KM_PER_DEG, dx[None, :] * KM_PER_DEG * coslat[r0:r1, None])
        window_best, window_out = best[r0:r1, c0:c1], out[r0:r1, c0:c1]
        take = depth > window_best
        window_best[take] = depth[take]
        window_out[take] = owner
    return out


def sea_margin(owner: np.ndarray, tile: int, radius_cols: int, radius_rows: int) -> np.ndarray:
    """Return the cells no tile owns within the (elliptical) radii of `tile`'s owned cells."""
    ys, xs = np.ogrid[-radius_rows:radius_rows + 1, -radius_cols:radius_cols + 1]
    structure = (xs / max(radius_cols, 1)) ** 2 + (ys / max(radius_rows, 1)) ** 2 <= 1.0
    return ndimage.binary_dilation(owner == tile, structure=structure) & (owner < 0)


def shared_faces(owner: np.ndarray, y1: float, res_deg: float = RES_DEG) -> pd.DataFrame:
    """Return the length (km) of the faces between cells of two different owners, per owner pair."""
    lat = y1 - (np.arange(owner.shape[0]) + 0.5) * res_deg
    parts = []
    a, b = owner[:, :-1], owner[:, 1:]
    m = (a >= 0) & (b >= 0) & (a != b)  # east-west neighbours: the face runs north-south
    parts.append(pd.DataFrame({"a": np.minimum(a[m], b[m]), "b": np.maximum(a[m], b[m]),
                               "length_km": res_deg * KM_PER_DEG}))
    a, b = owner[:-1, :], owner[1:, :]
    m = (a >= 0) & (b >= 0) & (a != b)  # north-south neighbours: the face runs east-west
    face_lat = np.broadcast_to(((lat[:-1] + lat[1:]) / 2)[:, None], a.shape)[m]
    parts.append(pd.DataFrame({"a": np.minimum(a[m], b[m]), "b": np.maximum(a[m], b[m]),
                               "length_km": res_deg * KM_PER_DEG * np.cos(np.deg2rad(face_lat))}))
    faces = pd.concat(parts, ignore_index=True)
    return faces.groupby(["a", "b"], as_index=False)["length_km"].sum()


def _lines_only(geom):
    """Return the line parts of a shared boundary; None where two tiles meet at points only."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("LineString", "MultiLineString"):
        return geom
    parts = [g for g in getattr(geom, "geoms", ()) if g.geom_type in ("LineString", "MultiLineString")]
    return shapely.union_all(parts) if parts else None


def _shapes(mask: np.ndarray, transform: Affine) -> list:
    return [shape(geom) for geom, _ in rasterio.features.shapes(mask.astype(np.uint8), mask=mask,
                                                                 transform=transform)]


def build_partition(pieces: gpd.GeoDataFrame, piece_tile: np.ndarray, margin_km: float,
                    res_deg: float = RES_DEG) -> dict:
    """Return the mock partition of `pieces` (owner tile per piece, -1 = left out).

    Keys: owned and margin (tile -> list of polygons), cells (tile -> [owned, margin] cell counts),
    bounds (tile -> [minx, miny, maxx, maxy] of owned and margin cells), edges (DataFrame a, b,
    length_km).
    """
    keep = piece_tile >= 0
    bounds = pieces.geometry.bounds.to_numpy()[keep]
    tiles = piece_tile[keep]
    labels = box_clusters(bounds, res_deg)
    pad = int(np.ceil(margin_km / (res_deg * KM_PER_DEG * 0.05))) + 2  # covers the margin up to ~87 deg
    owned: dict[int, list] = {}
    margin: dict[int, list] = {}
    cells: dict[int, list[int]] = {}
    extent: dict[int, list[float]] = {}
    edges = []
    radius_rows = max(1, round(margin_km / (res_deg * KM_PER_DEG)))
    unique_labels = np.unique(labels)
    for k, label in enumerate(unique_labels):
        members = labels == label
        b = bounds[members]
        x0 = np.floor(b[:, 0].min() / res_deg) * res_deg - pad * res_deg
        y0 = np.floor(b[:, 1].min() / res_deg) * res_deg - pad * res_deg
        x1 = np.ceil(b[:, 2].max() / res_deg) * res_deg + pad * res_deg
        y1 = np.ceil(b[:, 3].max() / res_deg) * res_deg + pad * res_deg
        nx, ny = round((x1 - x0) / res_deg), round((y1 - y0) / res_deg)
        if nx * ny > 2e7:
            print(f"  cluster {k + 1}/{len(unique_labels)}: {members.sum()} pieces on {nx * ny / 1e6:.0f} M cells",
                  flush=True)
        owner = owner_raster(b, tiles[members], x0, y1, nx, ny, res_deg)
        transform = Affine(res_deg, 0.0, x0, 0.0, -res_deg, y1)
        edges.append(shared_faces(owner, y1, res_deg))
        slices = ndimage.find_objects(owner + 1)  # slices[t]: the rows and columns holding owner t
        for tile in np.unique(tiles[members]):
            if tile >= len(slices) or slices[tile] is None:
                continue
            rows, cols = slices[tile]
            mid_lat = y1 - (rows.start + rows.stop) / 2 * res_deg
            radius_cols = max(1, round(margin_km / (res_deg * KM_PER_DEG * max(np.cos(np.deg2rad(mid_lat)), 0.05))))
            r0, r1 = max(0, rows.start - radius_rows), min(ny, rows.stop + radius_rows)
            c0, c1 = max(0, cols.start - radius_cols), min(nx, cols.stop + radius_cols)
            window = owner[r0:r1, c0:c1]
            sea = sea_margin(window, tile, radius_cols, radius_rows)
            own = window == tile
            w_transform = transform * Affine.translation(c0, r0)
            owned.setdefault(int(tile), []).extend(_shapes(own, w_transform))
            margin.setdefault(int(tile), []).extend(_shapes(sea, w_transform))
            count = cells.setdefault(int(tile), [0, 0])
            count[0] += int(own.sum())
            count[1] += int(sea.sum())
            rr, cc = np.nonzero(own | sea)
            bx = [x0 + (c0 + cc.min()) * res_deg, y1 - (r0 + rr.max() + 1) * res_deg,
                  x0 + (c0 + cc.max() + 1) * res_deg, y1 - (r0 + rr.min()) * res_deg]
            old = extent.get(int(tile))
            extent[int(tile)] = bx if old is None else [min(old[0], bx[0]), min(old[1], bx[1]),
                                                       max(old[2], bx[2]), max(old[3], bx[3])]
    edge_table = pd.concat(edges, ignore_index=True) if edges else pd.DataFrame(columns=["a", "b", "length_km"])
    edge_table = edge_table.groupby(["a", "b"], as_index=False)["length_km"].sum()
    return {"owned": owned, "margin": margin, "cells": cells, "bounds": extent, "edges": edge_table}


def exchange_layers(tiles: pd.DataFrame, edges: pd.DataFrame) -> pd.Series:
    """Return each tile's BFS layer over exchange edges from its component's hop-0 tiles (NaN: none reached)."""
    neighbours: dict[int, list[int]] = {}
    for a, b in edges[["a", "b"]].itertuples(index=False):
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    layer = pd.Series(np.nan, index=tiles.index, dtype=float)
    frontier = [int(t) for t in tiles.index[tiles["hop_distance"] == 0]]
    layer.loc[frontier] = 0
    depth = 0
    while frontier:
        depth += 1
        nxt = []
        for t in frontier:
            for n in neighbours.get(t, ()):
                if np.isnan(layer.loc[n]):
                    layer.loc[n] = depth
                    nxt.append(n)
        frontier = nxt
    return layer


def _area_km2(geoms: gpd.GeoSeries) -> np.ndarray:
    return geoms.to_crs(EQUAL_AREA_CRS).area.to_numpy() / 1e6


def _native_cells(bounds: np.ndarray) -> np.ndarray:
    return (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1]) * NATIVE_PER_DEG ** 2


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _land_image(mask_vrt: Path, bounds: tuple[float, float, float, float], width: int = 900) -> np.ndarray:
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    from lake_river_surface import LAND_CODE

    x0, y0, x1, y1 = bounds
    height = max(1, round(width * (y1 - y0) / (x1 - x0)))
    # DeltaDTM mask overviews average the codes, so they are bypassed.
    with rasterio.open(mask_vrt, OVERVIEW_LEVEL="NONE") as src:
        arr = src.read(1, window=from_bounds(*bounds, transform=src.transform), out_shape=(height, width),
                       resampling=Resampling.nearest, boundless=True, fill_value=255)
    return arr == LAND_CODE


def plot_region(name: str, bounds: tuple[float, float, float, float], current: gpd.GeoDataFrame,
                owned: gpd.GeoDataFrame, margin: gpd.GeoDataFrame, rectangles: gpd.GeoDataFrame,
                edges: gpd.GeoDataFrame, mask_vrt: Path | None, out: Path, stamp: str) -> None:
    """Draw the current tiles and the mock partition of one region side by side (quick-look)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from figure_style import (DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, apply_style, panel_letters, save_figure,
                              write_caption)

    apply_style()
    x0, y0, x1, y1 = bounds
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    aspect = (y1 - y0) / ((x1 - x0) * np.cos(np.deg2rad((y0 + y1) / 2)))
    fig, axes = plt.subplots(1, 2, figsize=(width_in, width_in / 2 * aspect + 0.9), layout="constrained")
    clip = box(*bounds)
    land = _land_image(mask_vrt, bounds) if mask_vrt is not None and mask_vrt.exists() else None
    for ax in axes:
        if land is not None:
            ax.imshow(np.where(land, 1.0, np.nan), extent=(x0, x1, y0, y1), cmap=ListedColormap([LAND_COLOR]),
                      interpolation="nearest", zorder=0)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
        ax.set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    near = current[current.intersects(clip)]
    for hop0, style in ((True, "-"), (False, "--")):
        sel = near[(near["hop_distance"] == 0) == hop0]
        if len(sel):
            sel.boundary.plot(ax=axes[0], color="black", linewidth=0.6, linestyle=style, zorder=2)
    o = owned[owned.intersects(clip)]
    if len(o):
        o.plot(ax=axes[1], color=[TILE_COLORS[int(t) % len(TILE_COLORS)] for t in o["tile_id"]], alpha=0.45,
               edgecolor="none", zorder=1)
    m = margin[margin.intersects(clip)]
    if len(m):
        m.plot(ax=axes[1], color=MARGIN_COLOR, edgecolor="none", zorder=1.5)
    r = rectangles[rectangles.intersects(clip)]
    if len(r):
        r.boundary.plot(ax=axes[1], color="black", linewidth=0.5, zorder=2)
    e = edges[edges.geometry.notna()]
    e = e[e.intersects(clip)]
    if len(e):
        e.plot(ax=axes[1], color=EDGE_COLOR, linewidth=1.2, zorder=3)
    panel_letters(axes[0], "a", label=f"Current tiles ({len(near)})")
    panel_letters(axes[1], "b", label=f"Mock partition ({len(r)})")
    fig.legend(handles=[Line2D([], [], color="black", linewidth=0.6, label="hop-0 tile"),
                        Line2D([], [], color="black", linewidth=0.6, linestyle="--", label="hop>=1 tile"),
                        Patch(color=TILE_COLORS[0], alpha=0.45, label="owned cells (colour per tile)"),
                        Patch(color=MARGIN_COLOR, label="sea margin (thin strip)"),
                        Line2D([], [], color="black", linewidth=0.5, label="rectangle"),
                        Line2D([], [], color=EDGE_COLOR, linewidth=1.2, label="exchange edge")],
               loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        f"Quick-look ({stamp}): the tile grid around {name.replace('_', ' ')} as built (a) and as a partition "
        "without overlaps (b).",
        "(a) Final tiles: hop-0 tiles (solid) with their 20 km sea pad, hop>=1 tiles (dashed); rectangles "
        "overlap at forced cuts, merges and pads.",
        "(b) Each tile's owned cells (one colour per tile, colours repeat), its sea margin (dark blue strip), its "
        "rectangle (black) and the edges where two tiles of one component meet and would exchange water levels "
        "(red). Land: DeltaDTM mask (grey). Lon/lat axes.",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, required=True,
                        help="the tile build's per-phase GeoPackages (01_ ... 04_*.gpkg)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--margin-km", type=float, default=1.0, help="sea margin around each tile's owned cells")
    parser.add_argument("--mask-vrt", type=Path, default=None, help="DeltaDTM mask VRT for the maps' land")
    parser.add_argument("--regions", nargs="*", default=list(REGIONS), choices=list(REGIONS))
    args = parser.parse_args()

    layers = {k: gpd.read_file(args.build_dir / v) for k, v in PHASE_FILES.items()}
    pieces, domains, tiles = layers["pieces"], layers["domains"], layers["tiles"]
    domain_tile = match_tiles(domains, tiles)
    piece_domain = assign_pieces(pieces, domains)
    piece_tile = np.where(piece_domain >= 0, domain_tile[np.maximum(piece_domain, 0)], -1)
    print(f"{len(tiles)} tiles, {len(domains)} merged domains ({(domain_tile < 0).sum()} not in the grid), "
          f"{len(pieces)} pieces ({(piece_domain < 0).sum()} in no domain, {(piece_tile < 0).sum()} left out)")

    part = build_partition(pieces, piece_tile, args.margin_km)
    tile_info = tiles.set_index("tile_id")
    ids = sorted(part["cells"])
    owned = gpd.GeoDataFrame({"tile_id": ids}, geometry=[shapely.union_all(part["owned"][t]) for t in ids],
                             crs="EPSG:4326")
    margin = gpd.GeoDataFrame({"tile_id": ids}, crs="EPSG:4326",
                              geometry=[shapely.union_all(part["margin"][t]) if part["margin"][t] else None
                                        for t in ids])
    rect_bounds = np.array([part["bounds"][t] for t in ids])
    rectangles = gpd.GeoDataFrame({"tile_id": ids}, geometry=[box(*b) for b in rect_bounds], crs="EPSG:4326")

    edges = part["edges"].copy()
    edges["same_component"] = (tile_info.loc[edges["a"], "component_id"].to_numpy()
                               == tile_info.loc[edges["b"], "component_id"].to_numpy())
    hop_a = tile_info.loc[edges["a"], "hop_distance"].to_numpy()
    hop_b = tile_info.loc[edges["b"], "hop_distance"].to_numpy()
    edges["relation"] = np.where(hop_a == hop_b, "equal hop", "hop step")
    lines = []
    for a, b in edges[["a", "b"]].itertuples(index=False):
        shared = owned.geometry.iloc[ids.index(a)].boundary.intersection(owned.geometry.iloc[ids.index(b)].boundary)
        lines.append(_lines_only(shared))
    edges_gdf = gpd.GeoDataFrame(edges, geometry=lines, crs="EPSG:4326")
    exchange = edges[edges["same_component"]]

    per_tile = pd.DataFrame({
        "tile_id": ids,
        "hop_distance": tile_info.loc[ids, "hop_distance"].to_numpy(),
        "component_id": tile_info.loc[ids, "component_id"].to_numpy(),
        "current_area_km2": _area_km2(tiles.set_index("tile_id").loc[ids].geometry),
        "rect_area_km2": _area_km2(rectangles.geometry),
        "owned_area_km2": _area_km2(owned.geometry),
        "current_native_Mcells": _native_cells(tiles.set_index("tile_id").loc[ids].geometry.bounds.to_numpy()) / 1e6,
        "rect_native_Mcells": _native_cells(rect_bounds) / 1e6,
        "active_native_Mcells": [sum(part["cells"][t]) * NATIVE_PER_CELL / 1e6 for t in ids],
        "exchange_neighbours": [int(((exchange["a"] == t) | (exchange["b"] == t)).sum()) for t in ids],
    }).set_index("tile_id")
    per_tile["exchange_layer"] = exchange_layers(per_tile, exchange)
    current_union = gpd.GeoSeries([shapely.union_all(tiles.geometry.to_numpy())], crs="EPSG:4326")
    rect_union = gpd.GeoSeries([shapely.union_all(rectangles.geometry.to_numpy())], crs="EPSG:4326")
    summary = pd.DataFrame([
        ("tiles", len(ids)),
        ("current rectangles, summed area (M km2)", per_tile["current_area_km2"].sum() / 1e6),
        ("current rectangles, union area (M km2)", _area_km2(current_union)[0] / 1e6),
        ("current rectangles, summed native cells (G)", per_tile["current_native_Mcells"].sum() / 1e3),
        ("mock rectangles, summed area (M km2)", per_tile["rect_area_km2"].sum() / 1e6),
        ("mock rectangles, union area (M km2)", _area_km2(rect_union)[0] / 1e6),
        ("mock rectangles, summed native cells (G)", per_tile["rect_native_Mcells"].sum() / 1e3),
        ("mock owned + sea margin, native cells (G)", per_tile["active_native_Mcells"].sum() / 1e3),
        ("mock owned area (M km2)", per_tile["owned_area_km2"].sum() / 1e6),
        ("sea margin (km)", args.margin_km),
        ("tile pairs sharing an edge", len(edges)),
        ("  of one component: exchange edges", len(exchange)),
        ("    equal hop (no exchange today)", int((exchange["relation"] == "equal hop").sum())),
        ("    exchange edge length (km)", exchange["length_km"].sum()),
        ("  of two components (no floodable link)", int((~edges["same_component"]).sum())),
        ("tiles without an exchange edge", int((per_tile["exchange_neighbours"] == 0).sum())),
        ("deepest exchange layer from hop-0 tiles", per_tile["exchange_layer"].max()),
        ("tiles no hop-0 tile reaches over exchange edges", int(per_tile["exchange_layer"].isna().sum())),
    ], columns=["quantity", "value"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpkg = args.out_dir / "tile_partition_mock.gpkg"
    gpkg.unlink(missing_ok=True)
    owned.merge(per_tile.reset_index(), on="tile_id").to_file(gpkg, layer="owned", driver="GPKG")
    margin.dropna().to_file(gpkg, layer="margin", driver="GPKG")
    rectangles.merge(per_tile.reset_index(), on="tile_id").to_file(gpkg, layer="rectangles", driver="GPKG")
    edges_gdf.to_file(gpkg, layer="edges", driver="GPKG")
    tiles.to_file(gpkg, layer="current", driver="GPKG")
    per_tile.to_csv(args.out_dir / "tile_partition_tiles.csv")
    summary.to_csv(args.out_dir / "tile_partition_summary.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:,.2f}".format):
        print(summary.to_string(index=False))

    stamp = f"build_partition_mock.py {_git_hash()}"
    for name in args.regions:
        plot_region(name, REGIONS[name], tiles, owned, margin.dropna(), rectangles,
                    edges_gdf[edges_gdf["same_component"]], args.mask_vrt, args.out_dir / f"partition_{name}.png",
                    stamp)
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
