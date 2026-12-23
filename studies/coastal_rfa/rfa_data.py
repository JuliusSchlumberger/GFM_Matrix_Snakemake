"""Load the ingested tables with every dataset in the DEM datum and in local mean sea level of 2020.

DEM datum (XGM2019e shape, EGM2008 level surface, tide free), SLR_0 = the 2020 sea level:
- production: the pipeline's scenario levels (storm tide + MDT + convention shift + 2020 offset);
- COAST-RP: its levels + the same MSL terms;
- RFA, variant "as published": EGM2008 levels + (N_EGM2008 - N_XGM2019e) + rise from 2011.5 to 2020;
- RFA, variant "converted": also + the pipeline's MDT convention shift, in case the RFA's MDT kept the
  TOPEX/Poseidon level surface and mean-tide system (the paper names only the geoid conversion).
Local MSL = DEM-datum level - production's 2020 MSL (MDT + convention shift + 2020 offset).
PRIMARY is "converted": as published, RFA v2 lies ~0.45 m above single-site gauge levels already at
RP2 (gauge_scores.py), about the convention shift; converted, that bias is < 0.1 m outside cyclone areas.
"""

import numpy as np
import pandas as pd

import rfa
import rfa_paths as sp

PRODUCT_RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
VARIANTS = {"A": "as published", "B": "converted"}
PRIMARY = "B"
WAVE_MATCH_KM = 100.0


def col(prefix: str, rp: int) -> str:
    return f"{prefix}_rp{rp}_m"


def load_support() -> pd.DataFrame:
    s = pd.read_parquet(sp.data_dir() / "support.parquet")
    mdt = s.mdt_m.fillna(0.0)  # as prepare_boundary_conditions.combine_scenarios
    s["msl2020_m"] = mdt + s.mdt_convention_shift_m + s.baseline_offset_m
    epoch = rfa.epoch_offset_m(s.baseline_offset_m.to_numpy())
    raw = s[[col("rfa", rp) for rp in rfa.RFA_RPS]].to_numpy()
    at_product_rps = rfa.interp_ln_rp(raw, rfa.RFA_RPS, PRODUCT_RPS)
    shift = {"A": s.geoid_offset_m.to_numpy() + epoch,
             "B": s.geoid_offset_m.to_numpy() + epoch + s.mdt_convention_shift_m.to_numpy()}
    new = {}
    for v, d in shift.items():
        for k, rp in enumerate(rfa.RFA_RPS):
            new[col(f"rfa{v}_dem", rp)] = raw[:, k] + d
            new[col(f"rfa{v}_lmsl", rp)] = raw[:, k] + d - s.msl2020_m.to_numpy()
        for k, rp in enumerate(PRODUCT_RPS):
            new[col(f"rfa{v}_dem_pr", rp)] = at_product_rps[:, k] + d
            new[col(f"rfa{v}_lmsl_pr", rp)] = at_product_rps[:, k] + d - s.msl2020_m.to_numpy()
    for rp in (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000):
        for part in ("total", "etc", "tc"):
            new[col(f"coastrp_{part}_dem", rp)] = s[col(f"coastrp_{part}", rp)] + s.msl2020_m
    return pd.concat([s, pd.DataFrame(new, index=s.index)], axis=1)


def load_stations() -> pd.DataFrame:
    """Product stations (no coastline nodes) with cyclone frequency, basin, AR6 region and wave climate."""
    s = load_support()
    tc = pd.read_parquet(sp.data_dir() / "stations_tc.parquet").set_index("support_index")
    st = s.loc[tc.index].join(tc.drop(columns="station_id"))
    waves_path = sp.data_dir() / "wave_climate.parquet"
    st["hs_am_mean_m"] = np.nan
    if waves_path.exists():
        w = pd.read_parquet(waves_path).dropna(subset=["hs_am_mean_m"])
        idx, km = rfa.nearest(rfa.ball_tree(w.lon, w.lat), st.lon, st.lat)
        st["hs_am_mean_m"] = np.where(km <= WAVE_MATCH_KM, w.hs_am_mean_m.to_numpy()[idx], np.nan)
    return st


def unique_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose station_id occurs once; COAST-RP repeats a few ids (currents_*) at different places."""
    return df[~df.station_id.duplicated(keep=False)]


def load_points(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(sp.data_dir() / "points.parquet", columns=columns)
