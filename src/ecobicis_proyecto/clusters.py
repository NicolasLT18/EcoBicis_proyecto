"""Cluster diagnostic: where moving bikes *inside* a zone cannot fix the problem.

For each zone (k-means of station coordinates):

* `udf_stations` = Σ over its stations of the minimum daily UDF (each station starts
  the day at its own best level): the lost trips that remain with perfect positioning
  station by station.
* `udf_zone` = minimum UDF of the zone treated as ONE big station (capacity = Σ docks,
  rates = Σ rates): the lost trips that remain even if bikes could be shuffled freely
  inside the zone all day. Trips that start and end inside the zone are left out of
  the rates, because they do not change the zone's stock.

A high `udf_zone` means the zone as a whole lacks bikes or docks at some time of day:
only bikes from outside or a reserve can help, so it is a candidate for a depot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .rates import HistoricalRates
from .udf import StationUDF


def assign_zones(coords: pd.DataFrame, stations, n_zones: int, seed: int = 0) -> pd.Series:
    c = coords.loc[list(stations)]
    km = KMeans(n_clusters=n_zones, n_init=4, random_state=seed).fit(c[["lat", "lon"]].to_numpy())
    return pd.Series(km.labels_, index=c.index, name="zone")


def internal_share(trips: pd.DataFrame, zones: pd.Series, days) -> pd.Series:
    """Per station: share of its rentals / returns that are trips inside its own zone."""
    t = trips[trips["pickup_at"].dt.normalize().isin(days)]
    zo = t["from_station"].map(zones)
    zd = t["to_station"].map(zones)
    inside = (zo == zd) & zo.notna()
    out_share = inside.groupby(t["from_station"]).mean()
    in_share = inside.groupby(t["to_station"]).mean()
    return pd.DataFrame({"rent_internal": out_share, "return_internal": in_share}).fillna(0)


def zone_diagnostic(forecaster: HistoricalRates, capacity: pd.Series, zones: pd.Series,
                    internal: pd.DataFrame, levels: pd.DataFrame, day, n_slots: int, cfg: dict,
                    top: int | None = None) -> pd.DataFrame:
    """`top`: compute the (expensive, one matrix of size Σ docks) zone UDF only for the
    `top` zones with the largest station-level UDF; the rest get NaN."""
    u_cfg, slot = cfg["udf"], cfg["time"]["slot_minutes"]
    station_sum = levels["udf_opt"].groupby(zones.reindex(levels.index)).sum().sort_values(ascending=False)
    chosen = set(station_sum.index[:top]) if top else set(station_sum.index)
    rows = []
    for z, members in zones.groupby(zones):
        sts = [s for s in members.index if s in levels.index]
        if not sts:
            continue
        lam = np.zeros(n_slots)
        mu = np.zeros(n_slots)
        for s in sts:
            l, m = forecaster.rates(s, day, 0, n_slots)
            share = internal.reindex([s]).fillna(0).iloc[0]
            lam += l * (1 - share["return_internal"])
            mu += m * (1 - share["rent_internal"])
        C = int(capacity.loc[sts].sum())
        if z not in chosen:
            rows.append({"zone": z, "stations": len(sts), "docks": C,
                         "udf_stations": float(levels.loc[sts, "udf_opt"].sum()), "udf_zone": np.nan,
                         "zone_opt_bikes": np.nan, "station_opt_bikes": int(levels.loc[sts, "opt_level"].sum()),
                         "net_inflow_day": float(lam.sum() - mu.sum()), "members": sts})
            continue
        u = StationUDF(C, lam, mu, slot_minutes=slot, substep_minutes=slot,
                       p=u_cfg["penalty_lost_rental"], h=u_cfg["penalty_lost_return"])
        rows.append({"zone": z, "stations": len(sts), "docks": C,
                     "udf_stations": float(levels.loc[sts, "udf_opt"].sum()),
                     "udf_zone": float(u.values.min()), "zone_opt_bikes": int(u.optimal_inventory()),
                     "station_opt_bikes": int(levels.loc[sts, "opt_level"].sum()),
                     "net_inflow_day": float(lam.sum() - mu.sum()),
                     "members": sts})
    out = pd.DataFrame(rows).set_index("zone")
    out["share_unfixable"] = out["udf_zone"] / out["udf_stations"].clip(lower=1e-9)
    return out.sort_values("udf_zone", ascending=False)


COMPASS = ["Este", "Noreste", "Norte", "Noroeste", "Oeste", "Suroeste", "Sur", "Sureste"]


def macro_zones(lat: np.ndarray, lon: np.ndarray, weights: np.ndarray, n: int, seed: int = 0):
    """Large k-means zones of the station map, named by direction from the system's centre.

    Returns (zone of each station, zone names)."""
    X = np.c_[lat, lon]
    km = KMeans(n_clusters=n, n_init=4, random_state=seed).fit(X, sample_weight=weights + 1)
    centre = np.average(X, axis=0, weights=weights + 1)
    c = km.cluster_centers_
    dist = np.hypot(c[:, 0] - centre[0], (c[:, 1] - centre[1]) * np.cos(np.radians(centre[0])))
    names = []
    for z in range(n):
        if z == int(np.argmin(dist)):
            names.append("Centro")
            continue
        ang = np.degrees(np.arctan2(c[z, 0] - centre[0], (c[z, 1] - centre[1]) * np.cos(np.radians(centre[0]))))
        names.append(COMPASS[int(((ang + 22.5) % 360) // 45)])
    # disambiguate repeated directions by distance from the centre
    out = list(names)
    for nm in set(names):
        idx = [z for z in range(n) if names[z] == nm]
        if len(idx) > 1:
            for z in idx:
                out[z] = f"{nm} ({'cerca' if dist[z] == min(dist[i] for i in idx) else 'lejos'})"
    return km.labels_, out
