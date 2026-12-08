"""Draw a return-period test's tiles from their characteristics; entry point `draw_sample()`.

Eligible: a connected bathtub at the RP10 level of at least MIN_ZONE_RP10_KM2 (SFINCS rarely floods more,
and compare_return_periods scores a tile only where SFINCS floods that much at every return period), a
level rising from RP10 to RP500, every stratum column known, not excluded. Cells: the terciles of the
level rise x the median halves of the bathtub's growth per metre of level and of its share behind a sill,
over the eligible tiles. Each cell takes an equal share of the sample; a cell short of it takes every
tile and the others share the rest. Within a cell the local pivotal method spreads the draw over
SPREAD_COLUMNS and the tile centres; phase A is drawn the same way within each cell's draw, so it is a
balanced sample itself. pi_sample = drawn / eligible in the cell; pi_phase_a = pi_sample x phase-A / drawn.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

SAMPLE_NAME = "rp_test_sample.csv"  # under the test's _analysis/: every tile's eligibility, cell, phase, pi
MIN_ZONE_RP10_KM2 = 1.0  # = compare_return_periods' default --min-flood-km2
RISE_COLUMN = "level_rise_m"
HALVED_COLUMNS = ("zone_growth_km2_per_m_per_km", "enclosed_rp500_pct")
RISE_LABELS = ("rise_low", "rise_mid", "rise_high")
HALF_LABELS = {"zone_growth_km2_per_m_per_km": ("steep", "flat"), "enclosed_rp500_pct": ("open", "sill")}
SPREAD_COLUMNS = ("tc_coast_pct", "hydrograph_range_rp10_m", "peak_hold_rp10_h", "friction_shift_m_per_km",
                  "river_pct", "population_rp500", "storage_inflow_ratio_rp500", "edge_rp500_pct")
PHASES = ("A", "B")


def eligibility(chars: pd.DataFrame, exclude: Iterable[int] = ()) -> pd.Series:
    """Return per tile "" when eligible, else why not: excluded, missing, small_zone or no_rise."""
    excluded = set(int(t) for t in exclude)
    strata = [RISE_COLUMN, *HALVED_COLUMNS, "zone_rp10_km2"]
    reason = pd.Series("", index=chars.index, dtype=object)
    reason[chars[RISE_COLUMN] <= 0] = "no_rise"
    reason[chars["zone_rp10_km2"] < MIN_ZONE_RP10_KM2] = "small_zone"
    reason[chars[strata].isna().any(axis=1)] = "missing"
    reason[chars["tile_id"].astype(int).isin(excluded)] = "excluded"
    return reason


def cells(chars: pd.DataFrame) -> pd.Series:
    """Return each tile's cell, e.g. "rise_mid/flat/sill", from the eligible tiles' terciles and medians."""
    rise = pd.qcut(chars[RISE_COLUMN].rank(method="first"), len(RISE_LABELS), labels=list(RISE_LABELS))
    label = rise.astype(str)
    for column in HALVED_COLUMNS:
        lo, hi = HALF_LABELS[column]
        label = label + "/" + np.where(chars[column] > chars[column].median(), hi, lo)
    return label


def allocate(sizes: pd.Series, n: int) -> pd.Series:
    """Return how many of `n` each cell takes: equal shares, a cell capped at its size, the rest shared.

    A remainder smaller than the open cells goes to those with the most tiles left (then by label).
    """
    if not 0 <= n <= int(sizes.sum()):
        raise ValueError(f"cannot draw {n} of {int(sizes.sum())} tiles")
    take = pd.Series(0, index=sizes.index, dtype="int64")
    left = n
    while left:
        room = sizes - take
        open_ = room[room > 0]
        share = left // len(open_)
        if share == 0:
            order = sorted(open_.index, key=lambda c: (-open_[c], c))[:left]
            take[order] += 1
            break
        add = np.minimum(open_, share).astype("int64")
        take[open_.index] += add
        left -= int(add.sum())
    return take


def spread_space(chars: pd.DataFrame) -> np.ndarray:
    """Return the coordinates the draw spreads over: SPREAD_COLUMNS as ranks in [-1, 1], the centre on the sphere.

    An unknown value sits at the middle rank.
    """
    ranks = [(chars[c].rank(pct=True).fillna(0.5).to_numpy() * 2.0 - 1.0) for c in SPREAD_COLUMNS]
    lon, lat = np.radians(chars["lon_deg"].to_numpy()), np.radians(chars["lat_deg"].to_numpy())
    sphere = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    return np.column_stack([*ranks, *sphere])


def local_pivotal(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a mask of `n` of the rows of `x` drawn with equal inclusion probabilities, spread over `x`.

    Local pivotal method 2 (Grafström, Lundström and Schelin 2012, Biometrics 68: 514-520): a random
    undecided unit and its nearest undecided neighbour settle their probabilities pairwise until all
    are 0 or 1, so neighbours are rarely drawn together.
    """
    size = len(x)
    if not 0 <= n <= size:
        raise ValueError(f"cannot draw {n} of {size}")
    p = np.full(size, n / size if size else 0.0)
    distance = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1))
    eps = 1e-9
    while True:
        undecided = np.flatnonzero((p > eps) & (p < 1.0 - eps))
        if len(undecided) < 2:
            break
        i = rng.choice(undecided)
        others = undecided[undecided != i]
        j = others[np.argmin(distance[i, others])]
        total = p[i] + p[j]
        if total < 1.0:
            p[i], p[j] = (0.0, total) if rng.random() < p[j] / total else (total, 0.0)
        else:
            p[i], p[j] = (1.0, total - 1.0) if rng.random() < (1.0 - p[j]) / (2.0 - total) else (total - 1.0, 1.0)
    for k in np.flatnonzero((p > eps) & (p < 1.0 - eps)):  # float rounding of the last unit
        p[k] = float(rng.random() < p[k])
    drawn = p > 0.5
    if drawn.sum() != n:
        raise RuntimeError(f"local pivotal draw ended with {drawn.sum()} of {n} units")
    return drawn


def draw_sample(chars: pd.DataFrame, n: int, n_phase_a: int, seed: int, exclude: Iterable[int] = ()) -> pd.DataFrame:
    """Draw `n` tiles of `chars` (rp_test_characteristics.read_characteristics), `n_phase_a` of them in phase A.

    Returns one row per tile of `chars`: tile_id, reason (empty when eligible), cell, sampled, phase
    ("A", "B" or empty), pi_sample, pi_phase_a (NaN where not eligible), sorted by tile_id.
    """
    if not 0 < n_phase_a <= n:
        raise ValueError(f"need 0 < phase A ({n_phase_a}) <= sample ({n})")
    chars = chars.sort_values("tile_id").reset_index(drop=True)
    reason = eligibility(chars, exclude)
    eligible = chars[reason == ""].reset_index(drop=True)
    cell = cells(eligible)
    sizes = cell.value_counts().sort_index()
    take = allocate(sizes, n)
    take_a = allocate(take, n_phase_a)
    x = spread_space(eligible)
    rng = np.random.default_rng(seed)
    sampled = np.zeros(len(eligible), dtype=bool)
    phase_a = np.zeros(len(eligible), dtype=bool)
    pi_sample = np.zeros(len(eligible))
    pi_phase_a = np.zeros(len(eligible))
    for label in sizes.index:
        members = np.flatnonzero(cell.to_numpy() == label)
        drawn = members[local_pivotal(x[members], int(take[label]), rng)]
        first = drawn[local_pivotal(x[drawn], int(take_a[label]), rng)] if len(drawn) else drawn
        sampled[drawn], phase_a[first] = True, True
        pi_sample[members] = take[label] / sizes[label]
        pi_phase_a[members] = pi_sample[members] * (take_a[label] / take[label] if take[label] else 0.0)
    design = pd.DataFrame({"tile_id": eligible["tile_id"].astype(int), "cell": cell.to_numpy(), "sampled": sampled,
                           "phase": np.where(phase_a, "A", np.where(sampled, "B", "")),
                           "pi_sample": pi_sample, "pi_phase_a": pi_phase_a})
    out = pd.DataFrame({"tile_id": chars["tile_id"].astype(int), "reason": reason.to_numpy()})
    out = out.merge(design, on="tile_id", how="left")
    out["sampled"] = out["sampled"].fillna(False).astype(bool)
    out["phase"] = out["phase"].fillna("")
    out["cell"] = out["cell"].fillna("")
    return out


def write_sample(sample: pd.DataFrame, path) -> None:
    """Write a draw_sample table as CSV (temp file, then renamed)."""
    from config_utils import atomic_write, retry_transient_io

    retry_transient_io(atomic_write, path, lambda f: sample.to_csv(f, index=False), newline="")


def read_sample(path) -> pd.DataFrame:
    """Read a draw_sample table; empty text columns stay empty strings."""
    from config_utils import retry_transient_io

    text = {"reason": str, "cell": str, "phase": str}
    sample = retry_transient_io(pd.read_csv, path, dtype=text)
    return sample.fillna(dict.fromkeys(text, "")).astype({"sampled": bool})


def phase_tiles(sample: pd.DataFrame, phase: str) -> list[str]:
    """Return the tile ids a phase runs, sorted: phase A its own, phase B every drawn tile."""
    if phase not in PHASES:
        raise ValueError(f"phase {phase!r}: one of {PHASES}")
    wanted = sample["phase"] == "A" if phase == "A" else sample["sampled"]
    return [str(t) for t in sorted(sample.loc[wanted, "tile_id"].astype(int))]


def design_weights(sample: pd.DataFrame, tiles: Iterable[int]) -> pd.DataFrame:
    """Return tile_id, cell and weight (1 / inclusion probability) of `tiles`, all drawn tiles of `sample`.

    Phase A's probabilities when every one of `tiles` is a phase-A tile, else the whole draw's.
    """
    wanted = {int(t) for t in tiles}
    rows = sample[sample["tile_id"].astype(int).isin(wanted)]
    if len(rows) != len(wanted) or not rows["sampled"].all():
        raise ValueError(f"{len(wanted) - int(rows['sampled'].sum())} tile(s) not drawn in the sample")
    pi = rows["pi_phase_a"] if (rows["phase"] == "A").all() else rows["pi_sample"]
    return pd.DataFrame({"tile_id": rows["tile_id"].astype(int).to_numpy(), "cell": rows["cell"].to_numpy(),
                         "weight": 1.0 / pi.to_numpy(dtype=float)}).sort_values("tile_id", ignore_index=True)
