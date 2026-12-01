"""Static night positioning (Raviv & Kolka 2013, §5) and its replay evaluation.

1. For every station, the UDF of a whole operating day (05:00 → 01:00) from the
   forecaster's rates gives the best inventory to have at 05:00.
2. On held-out days, each station's day is replayed with **no daytime vehicles**
   from four starting levels: the real one (reconstructed 05:00 inventory); the
   UDF allocation of the **same number of bikes** (`allocate_budget`); the
   unconstrained UDF optimum (needs more bikes than the system has); and half the
   capacity. Lost rentals / returns measure how much work is left for daytime
   rebalancing (the paper's metric).

Replay demand = the real user events of that day, plus the demand the data could
not show: for every minute the station was really empty (full), extra rental
(return) attempts are sampled at the estimated rate μ (λ). Without that, a replay
would only contain trips that succeeded under the real operation.

Stations are replayed independently (as in the paper): a rental lost at A does not
remove the corresponding return at B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .inventory import KIND_PICKUP, KIND_RETURN
from .rates import HistoricalRates
from .udf import StationUDF


def optimal_levels(forecaster: HistoricalRates, capacity: pd.Series, stations, day: pd.Timestamp,
                   n_slots: int, cfg: dict) -> pd.DataFrame:
    """UDF-optimal 05:00 inventory per station, with the UDF curve."""
    u_cfg = cfg["udf"]
    rows = []
    for st in stations:
        C = int(capacity.get(st, 0))
        if C <= 0:
            continue
        lam, mu = forecaster.rates(st, day, 0, n_slots)
        u = StationUDF(C, lam, mu, slot_minutes=cfg["time"]["slot_minutes"],
                       substep_minutes=cfg["time"]["slot_minutes"],
                       p=u_cfg["penalty_lost_rental"], h=u_cfg["penalty_lost_return"])
        rows.append({"station": st, "capacity": C, "opt_level": u.optimal_inventory(),
                     "udf_opt": float(u.values.min()), "udf_curve": u.values,
                     "rentals_day": float(mu.sum()), "returns_day": float(lam.sum())})
    return pd.DataFrame(rows).set_index("station")


def allocate_budget(levels: pd.DataFrame, budget: int) -> pd.Series:
    """Best 05:00 levels when only `budget` bikes are available in total.

    The UDF is convex, so each extra bike at a station saves no more than the previous
    one. Giving the `budget` largest marginal savings across all stations is therefore
    optimal (no station receives a bike before an earlier, larger saving of its own).
    Bikes that would increase a station's UDF are never placed.
    """
    gains, owner = [], []
    for st, curve in levels["udf_curve"].items():
        g = -np.diff(curve)                       # saving of the (i+1)-th bike
        gains.append(g)
        owner.append(np.full(len(g), st))
    gains, owner = np.concatenate(gains), np.concatenate(owner)
    order = np.argsort(-gains, kind="stable")
    chosen = order[: max(int(budget), 0)]
    chosen = chosen[gains[chosen] > 0]
    alloc = pd.Series(owner[chosen]).value_counts()
    return alloc.reindex(levels.index, fill_value=0).astype(int)


def replay_station_day(i0: int, capacity: int, times: np.ndarray, is_rental: np.ndarray
                       ) -> tuple[int, int]:
    """Replay one station's demand events from inventory i0. Returns (lost rentals, lost returns)."""
    inv, lost_r, lost_d = int(i0), 0, 0
    for rent in is_rental[np.argsort(times, kind="stable")]:
        if rent:
            if inv == 0:
                lost_r += 1
            else:
                inv -= 1
        else:
            if inv >= capacity:
                lost_d += 1
            else:
                inv += 1
    return lost_r, lost_d


def latent_demand(slot_rows: pd.DataFrame, rates: pd.DataFrame, slot_minutes: int,
                  rng: np.random.Generator) -> pd.DataFrame:
    """Sample rental (return) attempts that went unobserved while the station was empty (full).

    `slot_rows`: one station-day of the operating-calendar slot table.
    `rates`: that station's rates for the day type, indexed by slot_of_day.
    """
    out = []
    for r in slot_rows.itertuples(index=False):
        if r.slot_of_day not in rates.index:
            continue
        for minutes, rate, rent in ((r.min_empty, rates.at[r.slot_of_day, "mu"], True),
                                    (r.min_full, rates.at[r.slot_of_day, "lam"], False)):
            if minutes <= 0 or not np.isfinite(rate) or rate <= 0:
                continue
            n = rng.poisson(rate * minutes / slot_minutes)
            if n:
                # the censored minutes' position inside the slot is unknown: spread uniformly
                offs = rng.uniform(0, slot_minutes, n)
                out.append(pd.DataFrame({"ts": r.slot + pd.to_timedelta(offs, unit="min"), "rent": rent}))
    if out:
        return pd.concat(out, ignore_index=True)
    return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns]"), "rent": pd.Series(dtype=bool)})


def evaluate_static(events: pd.DataFrame, slots: pd.DataFrame, rates: pd.DataFrame,
                    levels: pd.DataFrame, days, cfg: dict, with_latent: bool = True
                    ) -> pd.DataFrame:
    """Lost trips per station-day without daytime vehicles, for each starting policy.

    The stations evaluated are those in `levels`; the UDF reallocation moves bikes
    only among them.
    """
    t = cfg["time"]
    slot_min = t["slot_minutes"]
    n_slots = int(t["day_length_hours"] * 60 // slot_min)
    rng = np.random.default_rng(cfg["study"].get("latent_demand_seed", 0))
    day_start = pd.Timedelta(hours=t["day_start_hour"])
    stations = list(levels.index)

    user = events[events["kind"].isin([KIND_PICKUP, KIND_RETURN]) & events["station"].isin(stations)]
    user_groups = dict(tuple(user.groupby("station")))
    sl = slots[slots["station"].isin(stations) & slots["date"].isin(days) & (slots["slot_of_day"] < n_slots)]
    sl = sl.sort_values("slot")
    events_per_day = sl.groupby(["station", "date"])[["pickups", "returns"]].sum().sum(axis=1)
    open_days = set(events_per_day[events_per_day > cfg["data"]["closed_station_day_max_events"]].index)
    sl_groups = {k: g for k, g in sl.groupby(["station", "date"]) if k in open_days}

    # real 05:00 inventory per station-day, and the same number of bikes re-allocated by the UDF
    actual = {k: int(np.clip(g["inv_start"].iloc[0], 0, levels.at[k[0], "capacity"]))
              for k, g in sl_groups.items()}
    budget_alloc = {}
    for day in days:
        present = [st for st in stations if (st, day) in actual]
        if present:
            budget = sum(actual[(st, day)] for st in present)
            budget_alloc[day] = allocate_budget(levels.loc[present], budget)

    rows = []
    for (st, day), sd in sl_groups.items():
        C = int(levels.at[st, "capacity"])
        t0 = day + day_start
        t1 = t0 + pd.Timedelta(minutes=n_slots * slot_min)
        ev_st = user_groups.get(st, user.iloc[:0])
        e = ev_st[(ev_st["ts"] >= t0) & (ev_st["ts"] < t1)]
        times = e["ts"].to_numpy()
        is_rent = (e["kind"] == KIND_PICKUP).to_numpy()
        n_latent = 0
        if with_latent:
            day_type = sd["day_type"].iloc[0]
            r_st = rates[(rates["station"] == st) & (rates["day_type"] == day_type)].set_index("slot_of_day")
            lat = latent_demand(sd, r_st, slot_min, rng)
            n_latent = len(lat)
            times = np.concatenate([times, lat["ts"].to_numpy()])
            is_rent = np.concatenate([is_rent, lat["rent"].to_numpy()])
        starts = {"real": actual[(st, day)], "udf": int(budget_alloc[day][st]),
                  "udf_sin_limite": int(levels.at[st, "opt_level"]), "mitad": C // 2}
        for policy, i0 in starts.items():
            lr, ld = replay_station_day(i0, C, times, is_rent)
            rows.append({"station": st, "date": day, "policy": policy, "i0": i0,
                         "lost_rentals": lr, "lost_returns": ld, "lost_total": lr + ld,
                         "demand": len(times), "latent": n_latent})
    return pd.DataFrame(rows)
