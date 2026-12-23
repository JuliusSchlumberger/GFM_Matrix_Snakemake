"""Pure helpers of the coastal RFA review: neighbours, matching, RP interpolation, hydrograph rescaling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from earth import EARTH_RADIUS_KM  # noqa: E402
from storm_tide_hydrograph import scale_to_peak  # noqa: E402

RFA_RPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
COMMON_RPS = (2, 5, 10, 50, 100, 500, 1000)  # in the RFA, the storm-tide product and COAST-RP
JUMP_CAUSES = ("setup class", "record type", "1° region", "none")
# Collings et al. (2026) remove each record's mean over the 19-year epoch centred on 2011; the
# pipeline's 2020 offset counts from AR6's 1995-2014 baseline (centred on 2005).
RFA_EPOCH_YEAR = 2011.5
AR6_BASELINE_YEAR = 2005.0
LEVEL_YEAR = 2020.0
SMOOTH_CHUNK = 100_000  # query points per neighbour search, bounds memory on dense coasts


def ball_tree(lon, lat) -> BallTree:
    return BallTree(np.radians(np.column_stack([lat, lon])), metric="haversine")


def query_radians(lon, lat) -> np.ndarray:
    return np.radians(np.column_stack([lat, lon]))


def nearest(tree: BallTree, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Return (index, distance km) of the nearest tree point to each query point."""
    dist, idx = tree.query(query_radians(lon, lat), k=1)
    return idx[:, 0], dist[:, 0] * EARTH_RADIUS_KM


def neighbour_pairs(lon, lat, max_km: float, k: int = 2) -> pd.DataFrame:
    """Unique pairs (i < j) of each point and its k nearest others within max_km, with distance_km."""
    tree = ball_tree(lon, lat)
    dist, idx = tree.query(query_radians(lon, lat), k=k + 1)
    i = np.repeat(np.arange(len(lon)), k)
    j, d = idx[:, 1:].ravel(), dist[:, 1:].ravel() * EARTH_RADIUS_KM
    keep = (d <= max_km) & (i != j)
    a, b = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])
    pairs = pd.DataFrame({"i": a, "j": b, "distance_km": d[keep]})
    return pairs.drop_duplicates(["i", "j"]).reset_index(drop=True)


def jump_cause(pairs: pd.DataFrame, setup: np.ndarray, record: np.ndarray, region: np.ndarray) -> np.ndarray:
    """First of JUMP_CAUSES that differs between the two points of each pair."""
    i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
    return np.select([setup[i] != setup[j], record[i] != record[j], region[i] != region[j]],
                     list(JUMP_CAUSES[:3]), default=JUMP_CAUSES[3])


def interp_ln_rp(levels: np.ndarray, rps_from, rps_to) -> np.ndarray:
    """Interpolate levels (n, len(rps_from)) linearly in ln(RP) to rps_to; extrapolates from the end segments."""
    x = np.log(np.asarray(rps_from, dtype=float))
    out = np.empty((levels.shape[0], len(rps_to)))
    for c, rp in enumerate(rps_to):
        t = np.log(rp)
        k = int(np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2))
        w = (t - x[k]) / (x[k + 1] - x[k])
        out[:, c] = (1.0 - w) * levels[:, k] + w * levels[:, k + 1]
    return out


def decreasing_rows(levels: np.ndarray, tol_m: float = 1e-3) -> np.ndarray:
    """True where a level falls by more than tol_m from one RP to the next."""
    return (np.diff(levels, axis=1) < -tol_m).any(axis=1)


def match_within(tree: BallTree, values: np.ndarray, lon, lat, radius_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Median of `values` (n_tree, m) over tree points within radius_km of each query; (median, count)."""
    near = tree.query_radius(query_radians(lon, lat), r=radius_km / EARTH_RADIUS_KM)
    med = np.full((len(near), values.shape[1]), np.nan)
    count = np.array([len(n) for n in near])
    for q in np.flatnonzero(count):
        med[q] = np.median(values[near[q]], axis=0)
    return med, count


def idw(tree: BallTree, values: np.ndarray, lon, lat, k: int = 5, power: float = 3.0) -> np.ndarray:
    """Inverse-distance mean (great circle) of `values` (n_tree, m) over the k nearest tree points."""
    dist, idx = tree.query(query_radians(lon, lat), k=k)
    w = 1.0 / np.maximum(dist * EARTH_RADIUS_KM, 1e-3) ** power
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("qk,qkm->qm", w, values[idx])


def monotone_in_rp(levels: np.ndarray) -> np.ndarray:
    """Levels (n, RP ascending) raised to the running maximum: a return level cannot fall with RP."""
    return np.maximum.accumulate(levels, axis=1)


def gaussian_smooth(tree: BallTree, values: np.ndarray, lon, lat, sigma_km: float) -> np.ndarray:
    """Gaussian-weighted mean (great circle, cut at 3 sigma) of `values` (n_tree,) or (n_tree, m) per query point."""
    query = query_radians(lon, lat)
    out = np.full((len(query), *values.shape[1:]), np.nan)
    for start in range(0, len(query), SMOOTH_CHUNK):
        near, dist = tree.query_radius(query[start:start + SMOOTH_CHUNK], r=3.0 * sigma_km / EARTH_RADIUS_KM,
                                       return_distance=True)
        for q, (n, d) in enumerate(zip(near, dist), start):
            if len(n):
                w = np.exp(-0.5 * (d * EARTH_RADIUS_KM / sigma_km) ** 2)
                out[q] = np.dot(w, values[n]) / w.sum()
    return out


def coast_walk(lon, lat, edge_km: float, k: int = 4) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Lazy random walk over coastline points joined to their k nearest within edge_km; (matrix, step var km²).

    Values spread only from point to neighbouring point, so repeated steps follow the coast (and water
    narrower than edge_km), never a straight line across land or wider water. Each step moves to a
    neighbour with probability 1/2, adding variance 0.5 x mean squared edge length along the chain;
    points without a neighbour keep their value.
    """
    n = len(lon)
    dist, idx = ball_tree(lon, lat).query(query_radians(lon, lat), k=k + 1)
    d, j = dist[:, 1:].ravel() * EARTH_RADIUS_KM, idx[:, 1:].ravel()
    i = np.repeat(np.arange(n), k)
    keep = (d <= edge_km) & (i != j)
    adj = sparse.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n, n))
    sq = sparse.csr_matrix((d[keep] ** 2, (i[keep], j[keep])), shape=(n, n))
    adj, sq = adj.maximum(adj.T), sq.maximum(sq.T)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, degree, out=np.zeros(n), where=degree > 0)
    walk = sparse.diags(np.where(degree > 0, 0.5, 1.0)) + sparse.diags(0.5 * inv) @ adj
    return walk.tocsr(), 0.5 * np.asarray(sq.sum(axis=1)).ravel() * inv


def walk_steps(step_var_km2: np.ndarray, sigma_km: float) -> int:
    """Walk steps whose summed variance is sigma_km² at the median step of linked points."""
    return max(1, int(round(sigma_km ** 2 / np.median(step_var_km2[step_var_km2 > 0]))))


def walk_smooth(walk: sparse.csr_matrix, values: np.ndarray, steps: int) -> np.ndarray:
    for _ in range(steps):
        values = walk @ values
    return values


def epoch_offset_m(baseline_offset_m: np.ndarray) -> np.ndarray:
    """Sea-level rise from the RFA's epoch to 2020: the pipeline's regionalised 2020 offset, pro rata.

    Assumes a constant rate over 2005-2020 (AR6 global mean 0.049 m over 15 years, 3.3 mm/yr).
    """
    return np.asarray(baseline_offset_m) * (LEVEL_YEAR - RFA_EPOCH_YEAR) / (LEVEL_YEAR - AR6_BASELINE_YEAR)


def split_hydrograph(hydrograph: np.ndarray, shape: np.ndarray, negative_m: np.ndarray,
                     tide_peak_m: float) -> tuple[np.ndarray, float]:
    """Split a product hydrograph = tide window + negative surge + a * shape into (base, a).

    The tide at the window centre is taken as `tide_peak_m` (the event tide level, which the
    generator matches within its 5 cm tolerance), so `a` carries that tolerance as its error.
    """
    centre = len(hydrograph) // 2
    a = float(hydrograph[centre] - negative_m[centre] - tide_peak_m)
    return hydrograph - a * shape, a


def rescaled(base: np.ndarray, shape: np.ndarray, target_m: float) -> tuple[np.ndarray, float]:
    """Hydrograph peaking at target_m with only the positive surge rescaled; (hydrograph, amplitude)."""
    return scale_to_peak(base, shape, target_m)


def shifted(hydrograph: np.ndarray, target_m: float) -> np.ndarray:
    """Hydrograph moved up or down as a whole to peak at target_m (the pipeline's peak-relative use)."""
    return hydrograph + (target_m - np.nanmax(hydrograph))


def event_measures(hydrograph: np.ndarray, step_hr: float, below_peak_m: float = 0.5) -> dict:
    """Hours within below_peak_m of the peak, mean level, and the excess above peak - 1 m (m h)."""
    peak = np.nanmax(hydrograph)
    return {"hours_near_peak": float((hydrograph >= peak - below_peak_m).sum() * step_hr),
            "mean_level_m": float(np.nanmean(hydrograph)),
            "excess_m_h": float(np.clip(hydrograph - (peak - 1.0), 0.0, None).sum() * step_hr)}
