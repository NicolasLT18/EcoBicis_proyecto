"""Dispatch experiments (Phase 5): replay held-out weekdays under each policy and fleet size."""

from __future__ import annotations

import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from . import policies as P
from . import sim as S
from .clusters import macro_zones
from .rates import HistoricalRates
from .static import allocate_budget, latent_demand, optimal_levels

_SHARED: dict = {}      # filled before forking workers


def load_station_coords(gbfs_file) -> pd.DataFrame:
    with open(gbfs_file, encoding="utf-8") as f:
        g = pd.DataFrame(json.load(f)["data"]["stations"])
    g["id"] = g["short_name"].str.split("-").str[0].astype(int)
    return g.drop_duplicates("id").set_index("id")[["lat", "lon", "name"]]


def initial_inventory(net: S.Network, slots_day: pd.DataFrame, moves: pd.DataFrame, t5: pd.Timestamp
                      ) -> np.ndarray:
    """Bikes at each station at 05:00: docked (reconstructed) + bikes the operator was moving overnight.

    The reconstruction places an overnight move halfway through its window, so at 05:00
    those bikes look "on a truck". They are counted at their destination, since the
    night shift has delivered them by the morning.
    """
    pos = {sid: i for i, sid in enumerate(net.ids)}
    init = np.zeros(net.n, dtype=int)
    s0 = slots_day[slots_day["slot_of_day"] == 0].set_index("station")["inv_start"]
    for s, v in s0.items():
        if s in pos:
            init[pos[s]] += int(max(v, 0))
    transit = moves[(moves["removed_at"] <= t5) & (moves["delivered_at"] > t5)]
    for s, n in transit["to_station"].value_counts().items():
        if s in pos:
            init[pos[s]] += int(n)
    return np.minimum(init, net.capacity)


def real_moves_for_day(net: S.Network, moves: pd.DataFrame, t5: pd.Timestamp, horizon_min: float) -> pd.DataFrame:
    """The operator's reconstructed moves that start during the operating day, in minutes from 05:00.

    Moves already under way at 05:00 are in the initial inventory (see `initial_inventory`).
    """
    pos = {sid: i for i, sid in enumerate(net.ids)}
    end = t5 + pd.Timedelta(minutes=horizon_min)
    m = moves[(moves["removed_at"] >= t5) & (moves["removed_at"] < end)
              & moves["from_station"].isin(pos) & moves["to_station"].isin(pos)]
    return pd.DataFrame({
        "t_remove": (m["removed_at"] - t5).dt.total_seconds().to_numpy() / 60,
        "from_node": m["from_station"].map(pos).to_numpy(),
        "t_deliver": (m["delivered_at"] - t5).dt.total_seconds().to_numpy() / 60,
        "to_node": m["to_station"].map(pos).to_numpy(),
    }).sort_values("t_remove", ignore_index=True)


def latent_rentals_for_day(slots_day: pd.DataFrame, rates: pd.DataFrame, slot_min: int,
                           rng: np.random.Generator) -> pd.DataFrame:
    day_type = slots_day["day_type"].iloc[0]
    r = rates[rates["day_type"] == day_type]
    out = []
    for st, grp in slots_day[slots_day["min_empty"] > 0].groupby("station"):
        rr = r[r["station"] == st].set_index("slot_of_day")
        lat = latent_demand(grp.sort_values("slot"), rr, slot_min, rng)
        lat = lat[lat["rent"]]
        if len(lat):
            out.append(lat.assign(station=st)[["station", "ts"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["station", "ts"])


def depot_location(coords: pd.DataFrame, cluster) -> dict:
    c = coords.loc[[s for s in cluster if s in coords.index]]
    return {"lat": float(c["lat"].mean()), "lon": float(c["lon"].mean())}


def prepare(cfg: dict, inv, slots: pd.DataFrame, rates: pd.DataFrame, trips: pd.DataFrame, days) -> dict:
    """Everything the workers need, computed once."""
    t = cfg["time"]
    coords = load_station_coords(cfg["data"]["gbfs_file"])
    stations = sorted(set(slots["station"]) & set(inv.capacity.index) & set(coords.index))
    depot = depot_location(coords, cfg["study"]["focus_cluster"])
    net = S.build_network(inv.capacity, coords, stations)
    net_res = S.build_network(inv.capacity, coords, stations, depots=[depot])
    slots_per_day = 24 * 60 // t["slot_minutes"]
    n_slots = int(t["day_length_hours"] * 60 // t["slot_minutes"])
    fc = HistoricalRates(rates, slots_per_day)

    t0 = time.time()
    udfs = P.build_station_udfs(net, fc, days[0], n_slots, cfg)        # weekday rates
    print(f"   station UDFs built in {time.time() - t0:.0f} s")
    levels = optimal_levels(fc, inv.capacity, list(net.ids), days[0], n_slots, cfg)

    rng = np.random.default_rng(cfg["study"].get("latent_demand_seed", 0))
    day_data = {}
    t0 = time.time()
    for day in days:
        sd = slots[slots["date"] == day]
        t5 = day + pd.Timedelta(hours=t["day_start_hour"])
        lat = latent_rentals_for_day(sd, rates, t["slot_minutes"], rng)
        dem = S.build_demand(trips, net, day, t["day_start_hour"], n_slots * t["slot_minutes"], lat, rng)
        init = initial_inventory(net, sd, inv.moves, t5)
        night = allocate_budget(levels.loc[net.ids], int(init.sum())).to_numpy()
        real = real_moves_for_day(net, inv.moves, t5, n_slots * t["slot_minutes"])
        day_data[day] = {"demand": dem, "initial": init, "initial_udf": night, "real_moves": real}
        print(f"   day {day:%Y-%m-%d} prepared ({time.time() - t0:.0f} s)", flush=True)

    scfg = S.SimConfig.from_config(cfg)
    max_fleet = max(cfg["experiments"]["fleet_sizes"] + [cfg["fleet"]["vehicles"]])
    weights = np.zeros(net.n)
    for dd in day_data.values():
        np.add.at(weights, dd["demand"].origin, 1)
    starts = S.spread_vehicles(net, max_fleet, weights + 1)
    zc = cfg["zones"]
    macro = macro_zones(net.lat, net.lon, weights, zc.get("n_macro", 8))
    return {"cfg": cfg, "net": net, "net_res": net_res, "udfs": udfs, "day_data": day_data,
            "scfg": scfg, "starts": starts, "macro": macro, "demand_weights": weights}


def zone_starts(net: S.Network, vehicle_zone: np.ndarray, zone_of: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Starting station of each vehicle inside its home zone (k-means within the zone)."""
    from sklearn.cluster import KMeans
    out = np.zeros(len(vehicle_zone), dtype=int)
    for z in np.unique(vehicle_zone):
        vs = np.flatnonzero(vehicle_zone == z)
        st = np.flatnonzero(zone_of[: len(net.lat)] == z)
        X = np.c_[net.lat[st], net.lon[st]]
        k = min(len(vs), len(st))
        km = KMeans(n_clusters=k, n_init=2, random_state=0).fit(X, sample_weight=weights[st] + 1)
        d = ((X[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(-1)
        centres = st[np.argmin(d, axis=0)]
        out[vs] = np.resize(centres, len(vs))
    return out


def scenarios(cfg: dict) -> list[dict]:
    e = cfg["experiments"]
    base = cfg["fleet"]["vehicles"]
    stock = cfg["reserve"]["stock"]
    out = [{"policy": "sin_vehiculos", "fleet": 0, "reserve": 0, "night": "real"},
           {"policy": "operacion_real", "fleet": 0, "reserve": 0, "night": "real"}]
    for n in e["fleet_sizes"]:
        out.append({"policy": "umbral", "fleet": n, "reserve": 0, "night": "real"})
        out.append({"policy": "udf", "fleet": n, "reserve": 0, "night": "real"})
        out.append({"policy": "udf", "fleet": n, "reserve": stock, "night": "real"})
    for s in cfg["reserve"]["stock_options"]:
        if s not in (0, stock):
            out.append({"policy": "udf", "fleet": base, "reserve": s, "night": "real"})
    out.append({"policy": "udf", "fleet": base, "reserve": 0, "night": "udf"})
    out.append({"policy": "umbral", "fleet": base, "reserve": 0, "night": "udf"})
    return out


def robustness_scenarios(cfg: dict) -> list[dict]:
    """Operating scenarios (fleet share, load size, slower traffic) and a traffic sweep."""
    base = cfg["fleet"]["vehicles"]
    stock = cfg["reserve"]["stock"]
    out = []
    for name, sc in cfg["operating_scenarios"].items():
        fleet = int(round(base * sc["vehicle_share"]))
        common = {"fleet": fleet, "night": "real", "escenario": name, "capacity": sc["vehicle_capacity"],
                  "travel": sc["travel_time_factor"], "load_sec": sc["load_seconds_per_bike"]}
        out.append({**common, "policy": "umbral", "reserve": 0})
        out.append({**common, "policy": "udf", "reserve": 0})
        out.append({**common, "policy": "udf", "reserve": stock})
    for f in cfg["traffic_factors"]:
        for pol in ("umbral", "udf"):
            out.append({"policy": pol, "fleet": base, "reserve": 0, "night": "real", "escenario": f"trafico_x{f}",
                        "capacity": cfg["fleet"]["vehicle_capacity"], "travel": f,
                        "load_sec": cfg["fleet"]["load_seconds_per_bike"]})
    return out


def zonal_scenarios(cfg: dict) -> list[dict]:
    """Free UDF dispatch vs vehicles tied to macro zones (fixed, with lending, re-allocated by block)."""
    zc = cfg["zones"]
    out = []
    for n in zc["zonal_fleets"]:
        for z in ("fijas", "prestamo", "bloques"):
            out.append({"policy": "udf", "fleet": n, "reserve": 0, "night": "real", "zonas": z})
    # control: per-zone candidate lists but no home zones (is the gain the rule or the wider scan?)
    out.append({"policy": "udf", "fleet": cfg["fleet"]["vehicles"], "reserve": 0, "night": "real",
                "zonas": "candidatos"})
    sc = cfg["operating_scenarios"]["conservador"]
    fleet = int(round(cfg["fleet"]["vehicles"] * sc["vehicle_share"]))
    common = {"fleet": fleet, "reserve": 0, "night": "real", "escenario": "conservador",
              "capacity": sc["vehicle_capacity"], "travel": sc["travel_time_factor"],
              "load_sec": sc["load_seconds_per_bike"]}
    out.append({**common, "policy": "udf", "zonas": ""})
    out.append({**common, "policy": "udf", "zonas": "bloques"})
    return out


def current_operation_losses(slots: pd.DataFrame, rates: pd.DataFrame, days, cfg: dict) -> pd.DataFrame:
    """Lost trips under Ecobici's real operation, estimated from the data.

    Lost rentals ≈ μ × minutes the station was (reconstructed) empty; lost returns ≈
    λ × minutes full, over the operating day of each held-out day.
    """
    t = cfg["time"]
    slot_min = t["slot_minutes"]
    n_slots = int(t["day_length_hours"] * 60 // slot_min)
    s = slots[slots["date"].isin(days) & (slots["slot_of_day"] < n_slots)]
    s = s.merge(rates[["station", "day_type", "slot_of_day", "mu", "lam"]],
                on=["station", "day_type", "slot_of_day"], how="left").fillna({"mu": 0, "lam": 0})
    s["lost_rentals"] = s["mu"] * s["min_empty"] / slot_min
    s["lost_returns"] = s["lam"] * s["min_full"] / slot_min
    focus = s["station"].isin(cfg["study"]["focus_cluster"])
    per_day = s.groupby("date")[["lost_rentals", "lost_returns"]].sum()
    per_day["lost_total"] = per_day.sum(axis=1)
    per_day["lost_focus"] = (s[focus].groupby("date")[["lost_rentals", "lost_returns"]].sum().sum(axis=1)
                             .reindex(per_day.index, fill_value=0))
    return per_day


def make_sim(day, sc: dict, sh: dict | None = None) -> S.Simulator:
    """The simulator for one held-out day under one scenario (not yet run)."""
    sh = sh or _SHARED
    cfg = sh["cfg"]
    d = cfg["dispatch"]
    dd = sh["day_data"][day]
    use_res = sc["reserve"] > 0 and sc["policy"] == "udf"
    net = sh["net_res"] if use_res else sh["net"]
    init = dd["initial_udf"] if sc["night"] == "udf" else dd["initial"]
    if use_res:
        init = np.append(init, sc["reserve"])
    if sc["policy"] in ("sin_vehiculos", "operacion_real"):
        pol = P.NoVehicles()
    elif sc["policy"] == "umbral":
        pol = P.ThresholdPolicy(max_km=d["max_pair_distance_km"])
    else:
        udfs = sh["udfs"] + ([None] if use_res else [])
        plan = None
        if sc.get("zonas"):                              # zonal variant: fijas / prestamo / bloques
            zc = cfg["zones"]
            labels, _ = sh["macro"]
            zone_of = np.append(labels, -1) if use_res else labels
            plan = P.ZonePlan(zone_of, int(labels.max()) + 1, sc["fleet"], minimum=zc.get("min_vehicles", 2),
                              lend=sc["zonas"] in ("prestamo", "bloques"),
                              block_hours=zc.get("block_hours") if sc["zonas"] == "bloques" else None,
                              day_start_hour=cfg["time"]["day_start_hour"],
                              restrict=sc["zonas"] != "candidatos")
            plan.initial(udfs, init)
        pol = P.UDFDispatch(udfs, alarm_horizon_min=d["risk_horizon_hours"] * 60,
                            alarm_threshold=d["risk_threshold"], max_candidates=d["max_candidates_per_side"],
                            max_km=d["max_pair_distance_km"], min_value=d["min_value"], zones=plan)
    overrides = {"vehicles": sc["fleet"]}
    if "capacity" in sc:
        overrides.update(vehicle_capacity=sc["capacity"], travel_time_factor=sc["travel"],
                         load_min_per_bike=sc["load_sec"] / 60)
    scfg = S.SimConfig(**{**sh["scfg"].__dict__, **overrides})
    starts = sh["starts"][: sc["fleet"]]
    if sc["policy"] == "udf" and sc.get("zonas"):
        starts = zone_starts(net, plan.vehicle_zone, plan.zone_of, sh["demand_weights"])
    ext = dd["real_moves"] if sc["policy"] == "operacion_real" else None
    return S.Simulator(net, dd["demand"], init, pol, scfg, starts, external_moves=ext)


def run_one(args) -> dict:
    day, sc = args
    cfg = _SHARED["cfg"]
    sim = make_sim(day, sc)
    net = sim.net
    init = sim.initial
    m = sim.run()
    focus = np.isin(net.ids, cfg["study"]["focus_cluster"])
    m["lost_focus"] = int(sim.lost_rentals[focus].sum() + sim.lost_returns[focus].sum())
    m["lost_returns_focus"] = int(sim.lost_returns[focus].sum())
    return {"date": day, **sc, **m, "bikes_start": int(init[~net.is_depot].sum())}


def run_grid(shared: dict, days, workers: int = 4, scenario_list: list[dict] | None = None,
             task_timeout_s: float = 1800) -> pd.DataFrame:
    global _SHARED
    _SHARED = shared
    scenario_list = scenario_list or scenarios(shared["cfg"])
    tasks = [(day, sc) for day in days for sc in scenario_list]
    # longest (UDF) runs first for better load balancing
    tasks.sort(key=lambda t: (t[1]["policy"] != "udf", -t[1]["fleet"]))
    t0 = time.time()
    rows = []
    if workers > 1:
        with mp.get_context("fork").Pool(workers, maxtasksperchild=20) as pool:
            it = pool.imap_unordered(run_one, tasks, chunksize=1)
            for i in range(1, len(tasks) + 1):
                # a worker killed (e.g. out of memory) loses its task: fail instead of waiting forever
                row = it.next(timeout=task_timeout_s)
                rows.append(row)
                if i % 10 == 0 or i == len(tasks):
                    print(f"   {i}/{len(tasks)} runs ({time.time() - t0:.0f} s)", flush=True)
    else:
        rows = [run_one(t) for t in tasks]
    print(f"   {len(tasks)} simulated days in {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)
