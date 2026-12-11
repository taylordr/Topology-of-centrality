"""2-hour pronghorn steps: non-overlapping pairs, habitat at the start x, folds.

A pair is (location, location 2 hours later) for one individual: consecutive GPS
locations exactly 2 h apart whose previous location is also exactly 2 h earlier
(so the turning angle is defined). Pairs are chosen greedily in time order within
each individual so that no GPS location is used twice (about half as many pairs
as locations).

Habitat at x: the covariates MoveBench stored at x, taken from the observed
endpoint of the MoveBench 1-day step that ends at x (all three MoveBench splits).
Pairs without it (mostly locations MoveBench marks 'unused') are dropped. Covariates are
MoveBench's standardized values; an invalid value (e.g. snow index under cloud) is 0,
the layer mean, as in the 1-day analysis.

Geometry follows MoveBench: geodesic east/north offsets (local azimuthal
equidistant), heading = compass bearing of the step, start bearing = direction of
arrival at x, turn = heading - start bearing.

Folds: shuffle (seed 0), 60/20/20 train/validation/test.

Writes movement/results/pronghorn_2h_pairs.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA = os.path.join(os.environ.get("MOVEBENCH_DATA_ROOT", "/home/user/movebench_data"),
                    "releases/1.0.0/studies/aikens2024_pronghorn")
OUT = os.path.join(HERE, "results", "pronghorn_2h_pairs.csv")
ENV = ["ndvi", "ndsi", "elevation", "slope", "dist_water", "hii"]
TZ = "America/Denver"
SEED = 0
FRAC = (0.6, 0.2, 0.2)


def habitat_at_fixes():
    """point_id -> stored covariates at that GPS location (raw units)."""
    from movebench import Study
    from pronghorn_issf_time import load_split, short_name, STUDY_ID
    study = Study(STUDY_ID, release="1.0.0")
    rows = []
    steps = pd.read_csv(os.path.join(DATA, "steps-1d.csv"), usecols=["point_id_start", "point_id_end"])
    end_of = dict(zip(steps.point_id_start, steps.point_id_end))
    for split in ["train", "test_temporal", "test_individual"]:
        d = load_split(study, split)
        names = [short_name(b) for b in d["band_ids"]]
        env = d["env"][:, :, -1].double().numpy()      # invalid values already set to 0 (layer mean)
        ends = [end_of[int(p)] for p in d["point_id_start"].numpy()]
        rows.append(pd.DataFrame(env, columns=names).assign(point_id=np.array(ends)))
    h = pd.concat(rows).drop_duplicates("point_id").set_index("point_id")
    return h[ENV]


def build():
    from movebench.geometry import local_xy_m_from_lonlat
    t = pd.read_csv(os.path.join(DATA, "trajectories.csv"),
                    usecols=["individual-id", "timestamp", "point_id", "location-lat", "location-long"])
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True)
    t = t.sort_values(["individual-id", "timestamp"]).reset_index(drop=True)
    g = t.groupby("individual-id")
    nxt = {c: g[c].shift(-1) for c in ["timestamp", "point_id", "location-lat", "location-long"]}
    prv = {c: g[c].shift(1) for c in ["timestamp", "location-lat", "location-long"]}
    ok = (((nxt["timestamp"] - t.timestamp).dt.total_seconds() == 7200)
          & ((t.timestamp - prv["timestamp"]).dt.total_seconds() == 7200)).values

    used, keep = set(), []
    for i in np.where(ok)[0]:
        s, e = t.point_id[i], nxt["point_id"][i]
        if s not in used and e not in used:
            keep.append(i); used.update([s, e])
    keep = np.array(keep)
    lon, lat = t["location-long"].values[keep], t["location-lat"].values[keep]
    ex, ny = local_xy_m_from_lonlat(lon, lat, nxt["location-long"].values[keep], nxt["location-lat"].values[keep])
    px, py = local_xy_m_from_lonlat(lon, lat, prv["location-long"].values[keep], prv["location-lat"].values[keep])
    heading = np.mod(np.arctan2(ex, ny), 2 * np.pi)
    bearing = np.mod(np.arctan2(-px, -py), 2 * np.pi)          # direction of arrival at x
    turn = np.angle(np.exp(1j * (heading - bearing)))
    local = t.timestamp.iloc[keep].dt.tz_convert(TZ)
    p = pd.DataFrame({
        "point_id_start": t.point_id.values[keep], "point_id_end": nxt["point_id"].values[keep].astype(int),
        "individual": t["individual-id"].values[keep].astype(str), "timestamp_utc": t.timestamp.values[keep],
        "local_hour": local.dt.hour.values + local.dt.minute.values / 60, "month": local.dt.month.values,
        "doy": local.dt.dayofyear.values, "east_m": ex, "north_m": ny, "step_m": np.hypot(ex, ny),
        "heading": heading, "bearing": bearing, "turn": turn})
    p = p[p.step_m > 0].reset_index(drop=True)
    h = habitat_at_fixes()
    p = p.join(h, on="point_id_start", how="inner").reset_index(drop=True)
    n = len(p)
    perm = np.random.default_rng(SEED).permutation(n)
    n_tr, n_va = int(FRAC[0] * n), int(FRAC[1] * n)
    fold = np.empty(n, dtype=object)
    fold[perm[:n_tr]], fold[perm[n_tr:n_tr + n_va]], fold[perm[n_tr + n_va:]] = "train", "validation", "test"
    p["fold"] = fold
    print(f"{len(t)} GPS locations; {ok.sum()} 2-hour steps with a previous 2-hour step; "
          f"{len(keep)} non-overlapping pairs; {n} with habitat at x")
    return p


def load():
    if not os.path.exists(OUT):
        build().to_csv(OUT, index=False)
    return pd.read_csv(OUT, parse_dates=["timestamp_utc"])


if __name__ == "__main__":
    p = build()
    p.to_csv(OUT, index=False)
    print(p.fold.value_counts().to_dict(), p.groupby("month").size().to_dict())
