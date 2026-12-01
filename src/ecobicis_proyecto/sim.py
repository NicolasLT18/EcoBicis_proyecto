"""Replay simulator of one operating day with rebalancing vehicles (Phase 3).

Time is in minutes from the start of the operating day (05:00). Demand is the real
trips of a historical day plus the rental attempts the data could not show (sampled
at the estimated rate while the station was really empty; see `static.py`):

* a rental at an empty station is lost, and its trip (and return) never happens;
* a return at a full station is lost as a return: the rider rides on to the nearest
  station with a free dock (counted in `lost_returns`, the bike docks there later).

Vehicles carry up to `vehicle_capacity` bikes. Travel time = overhead + distance /
speed, with a slower speed in peak hours; loading and unloading take a fixed time
per bike. A policy (see `policies.py`) gives each idle vehicle its next job:

    Job(pickup=A, k=k, drop=B)   go to A, load up to k bikes, go to B, unload
    Job(pickup=None, drop=B)     unload what is on board at B

Policies are asked every `decision_interval_min` and whenever a vehicle becomes idle.
Reserve depots are extra nodes with unlimited storage and a given stock.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import haversine_km

# event types (ordering at equal times: vehicle actions, then users, then decisions)
EV_VEH_PICKUP, EV_VEH_DROP, EV_VEH_FREE, EV_RENT, EV_RETURN, EV_DECIDE, EV_EXT_REMOVE, EV_EXT_DELIVER = range(8)


@dataclass
class Job:
    drop: int
    pickup: int | None = None
    k: int = 0
    value: float = 0.0                       # policy's estimate, for logging


@dataclass
class DayDemand:
    """One day's demand on station indices 0..N-1 (minutes from day start)."""
    rent_t: np.ndarray        # rental attempt time
    origin: np.ndarray
    dest: np.ndarray
    duration: np.ndarray      # minutes from rental to return
    latent: np.ndarray        # bool: sampled unobserved attempt


@dataclass
class Network:
    """Stations (and optional depots appended at the end) with travel geometry."""
    ids: np.ndarray           # station ids (depots: negative ids)
    capacity: np.ndarray      # depots: large number
    lat: np.ndarray
    lon: np.ndarray
    is_depot: np.ndarray
    dist_km: np.ndarray = field(init=False)
    nearest: np.ndarray = field(init=False)    # stations ordered by distance, per station

    def __post_init__(self):
        lat, lon = self.lat, self.lon
        self.dist_km = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        d = self.dist_km.copy()
        d[:, self.is_depot] = np.inf
        self.nearest = np.argsort(d, axis=1)

    @property
    def n(self) -> int:
        return len(self.ids)


@dataclass
class SimConfig:
    vehicles: int = 49
    vehicle_capacity: int = 20
    load_min_per_bike: float = 0.5
    travel_overhead_min: float = 10.0
    speed_kmh_peak: float = 8.0
    speed_kmh_offpeak: float = 16.0
    road_factor: float = 1.3                 # road distance / straight-line distance
    travel_time_factor: float = 1.0          # scenario multiplier on every vehicle leg
    peak_hours: tuple = ((7, 10), (14, 16), (17, 20))
    day_start_hour: int = 5
    horizon_min: float = 1200.0
    decision_interval_min: float = 30.0
    rider_speed_kmh: float = 12.0
    max_diversions: int = 5

    @classmethod
    def from_config(cls, cfg: dict) -> "SimConfig":
        f, t, d = cfg["fleet"], cfg["time"], cfg["dispatch"]
        return cls(vehicles=f["vehicles"], vehicle_capacity=f["vehicle_capacity"],
                   load_min_per_bike=f["load_seconds_per_bike"] / 60,
                   travel_overhead_min=f["travel_overhead_min"], speed_kmh_peak=f["speed_kmh_peak"],
                   speed_kmh_offpeak=f["speed_kmh_offpeak"], road_factor=f.get("road_factor", 1.3),
                   peak_hours=tuple(tuple(p) for p in f["peak_hours"]), day_start_hour=t["day_start_hour"],
                   horizon_min=t["day_length_hours"] * 60, decision_interval_min=d["decision_interval_min"])


class Simulator:
    def __init__(self, net: Network, demand: DayDemand, initial: np.ndarray, policy,
                 cfg: SimConfig, vehicle_start: np.ndarray | None = None,
                 external_moves: pd.DataFrame | None = None):
        """`external_moves`: bike moves replayed as they happened (columns t_remove, from_node,
        t_deliver, to_node, in minutes from the day start), e.g. the operator's real moves."""
        self.external_moves = external_moves
        self.net, self.demand, self.policy, self.cfg = net, demand, policy, cfg
        self.inv = np.asarray(initial, dtype=np.int64).copy()
        self.initial = self.inv.copy()
        self.cap = net.capacity.astype(np.int64)
        assert np.all(self.inv[~net.is_depot] <= self.cap[~net.is_depot])
        n_v = cfg.vehicles
        if vehicle_start is None:
            vehicle_start = np.zeros(n_v, dtype=int)
        self.v_pos = np.asarray(vehicle_start[:n_v], dtype=int).copy()
        self.v_load = np.zeros(n_v, dtype=int)
        self.v_busy = np.zeros(n_v, dtype=bool)
        self.v_job: list[Job | None] = [None] * n_v
        self.pending = np.zeros(net.n, dtype=np.int64)   # planned net change by committed jobs
        self.now = 0.0
        # metrics
        self.lost_rentals = np.zeros(net.n, dtype=np.int64)
        self.lost_returns = np.zeros(net.n, dtype=np.int64)
        self.served = 0
        self.min_empty = np.zeros(net.n)
        self.min_full = np.zeros(net.n)
        self._last_t = np.zeros(net.n)
        self.vehicle_km = 0.0
        self.bikes_moved = 0
        self.jobs_log: list[dict] = []
        self._legs_min = 0.0               # total vehicle driving time, for the average leg
        self._legs = 0
        self.v_track: list[tuple[float, np.ndarray]] = []   # vehicle positions at each decision epoch
        self._heap: list = []
        self._seq = 0

    # ----------------------------------------------------------------- helpers
    def _push(self, t, kind, payload):
        heapq.heappush(self._heap, (t, kind, self._seq, payload))
        self._seq += 1

    def _touch(self, s):
        """Accumulate empty / full time at station s up to now (before its inventory changes)."""
        dt = self.now - self._last_t[s]
        if dt > 0 and not self.net.is_depot[s]:
            if self.inv[s] <= 0:
                self.min_empty[s] += dt
            elif self.inv[s] >= self.cap[s]:
                self.min_full[s] += dt
        self._last_t[s] = self.now

    def is_peak(self, t_min: float) -> bool:
        hour = (self.cfg.day_start_hour + t_min / 60) % 24
        return any(a <= hour < b for a, b in self.cfg.peak_hours)

    def travel_min(self, a: int, b: int, t_min: float | None = None) -> float:
        if a == b:
            return 0.0
        t_min = self.now if t_min is None else t_min
        speed = self.cfg.speed_kmh_peak if self.is_peak(t_min) else self.cfg.speed_kmh_offpeak
        drive = self.cfg.travel_overhead_min + self.net.dist_km[a, b] * self.cfg.road_factor / speed * 60
        return drive * self.cfg.travel_time_factor

    def travel_min_from(self, a: int, targets: np.ndarray, t_min: float | None = None) -> np.ndarray:
        t_min = self.now if t_min is None else t_min
        speed = self.cfg.speed_kmh_peak if self.is_peak(t_min) else self.cfg.speed_kmh_offpeak
        out = self.cfg.travel_overhead_min + self.net.dist_km[a, targets] * self.cfg.road_factor / speed * 60
        return np.where(targets == a, 0.0, out * self.cfg.travel_time_factor)

    def projected(self) -> np.ndarray:
        """Inventory after all committed jobs, clipped to [0, C]."""
        return np.clip(self.inv + self.pending, 0, self.cap)

    # -------------------------------------------------------------------- run
    def run(self) -> dict:
        d = self.demand
        for j in np.flatnonzero(d.rent_t < self.cfg.horizon_min):
            self._push(float(d.rent_t[j]), EV_RENT, int(j))
        t = 0.0
        while t < self.cfg.horizon_min:
            self._push(t, EV_DECIDE, None)
            t += self.cfg.decision_interval_min

        if self.external_moves is not None and len(self.external_moves):
            em = self.external_moves
            self._ext_taken = np.zeros(len(em), dtype=bool)
            for j, t_rm in enumerate(em["t_remove"].to_numpy()):
                if t_rm < self.cfg.horizon_min:
                    self._push(float(t_rm), EV_EXT_REMOVE, j)

        while self._heap:
            t, kind, _, payload = heapq.heappop(self._heap)
            if t >= self.cfg.horizon_min:
                break
            self.now = t
            if kind == EV_RENT:
                self._rent(payload)
            elif kind == EV_RETURN:
                self._return(*payload)
            elif kind == EV_VEH_PICKUP:
                self._vehicle_pickup(payload)
            elif kind == EV_VEH_DROP:
                self._vehicle_drop(payload)
            elif kind == EV_VEH_FREE:
                v, redecide = payload
                self.v_busy[v] = False
                self.v_job[v] = None
                if redecide:
                    self._decide([v])
            elif kind == EV_EXT_REMOVE:
                self._ext_remove(payload)
            elif kind == EV_EXT_DELIVER:
                self._ext_deliver(payload)
            elif kind == EV_DECIDE:
                self.v_track.append((t, self.v_pos.copy()))
                self._decide([v for v in range(len(self.v_pos)) if not self.v_busy[v]])
        self.now = self.cfg.horizon_min
        for s in range(self.net.n):
            self._touch(s)
        return self.metrics()

    def metrics(self) -> dict:
        st = ~self.net.is_depot
        return {
            "lost_rentals": int(self.lost_rentals[st].sum()),
            "lost_returns": int(self.lost_returns[st].sum()),
            "lost_total": int(self.lost_rentals[st].sum() + self.lost_returns[st].sum()),
            "served": int(self.served),
            "min_empty": float(self.min_empty[st].sum()),
            "min_full": float(self.min_full[st].sum()),
            "vehicle_km": float(self.vehicle_km),
            "bikes_moved": int(self.bikes_moved),
            "jobs": len(self.jobs_log),
            "legs_min": float(self._legs_min),
            "legs": int(self._legs),
        }

    # ------------------------------------------------------------------ users
    def _ext_remove(self, j):
        em = self.external_moves
        s = int(em["from_node"].iat[j])
        if self.inv[s] <= 0:                          # nothing to take in this replay
            return
        self._touch(s)
        self.inv[s] -= 1
        self.bikes_moved += 1
        self._push(float(em["t_deliver"].iat[j]), EV_EXT_DELIVER, j)

    def _ext_deliver(self, j):
        s = int(self.external_moves["to_node"].iat[j])
        for s2 in self.net.nearest[s]:                # full: leave it at the nearest station with room
            if self.inv[s2] < self.cap[s2]:
                self._touch(s2)
                self.inv[s2] += 1
                return

    def _rent(self, j):
        s = int(self.demand.origin[j])
        if self.inv[s] <= 0:
            self.lost_rentals[s] += 1
            return
        self._touch(s)
        self.inv[s] -= 1
        self.served += 1
        self._push(self.now + float(self.demand.duration[j]), EV_RETURN, (int(self.demand.dest[j]), 0))

    def _return(self, s, hops):
        if self.inv[s] < self.cap[s] or hops >= self.cfg.max_diversions:
            if self.inv[s] >= self.cap[s]:
                return                               # gave up: bike leaves the replay
            self._touch(s)
            self.inv[s] += 1
            return
        self.lost_returns[s] += 1
        for s2 in self.net.nearest[s][1:]:
            if self.inv[s2] < self.cap[s2]:
                ride = self.net.dist_km[s, s2] * self.cfg.road_factor / self.cfg.rider_speed_kmh * 60
                self._push(self.now + ride, EV_RETURN, (int(s2), hops + 1))
                return

    # --------------------------------------------------------------- vehicles
    def _decide(self, vehicles):
        if not vehicles:
            return
        jobs = self.policy.decide(self, vehicles) or {}
        for v, job in jobs.items():
            if job is not None and not self.v_busy[v]:
                self._start_job(v, job)

    def _start_job(self, v, job: Job):
        self.v_busy[v] = True
        self.v_job[v] = job
        if job.pickup is not None:
            self.pending[job.pickup] -= job.k
            self.pending[job.drop] += job.k
            leg = self.travel_min(self.v_pos[v], job.pickup)
            self._legs_min += leg
            self._legs += int(leg > 0)
            t = self.now + leg
            self.vehicle_km += self.net.dist_km[self.v_pos[v], job.pickup] * self.cfg.road_factor
            self._push(t, EV_VEH_PICKUP, v)
        else:
            self.pending[job.drop] += self.v_load[v]
            leg = self.travel_min(self.v_pos[v], job.drop)
            self._legs_min += leg
            self._legs += int(leg > 0)
            t = self.now + leg
            self.vehicle_km += self.net.dist_km[self.v_pos[v], job.drop] * self.cfg.road_factor
            self._push(t, EV_VEH_DROP, v)
        self.jobs_log.append({"t": self.now, "vehicle": v, "pickup": job.pickup, "drop": job.drop,
                              "k": job.k, "value": job.value})

    def _vehicle_pickup(self, v):
        job = self.v_job[v]
        A = job.pickup
        self.v_pos[v] = A
        self.pending[A] += job.k                     # the plan is now executed (or not)
        room = self.cfg.vehicle_capacity - self.v_load[v]
        take = int(min(job.k, room, max(self.inv[A], 0)))
        self._touch(A)
        self.inv[A] -= take
        self.v_load[v] += take
        self.pending[job.drop] += take - job.k       # deliver what was really loaded
        job.k = take
        t = self.now + take * self.cfg.load_min_per_bike
        leg = self.travel_min(A, job.drop, t)
        self._legs_min += leg
        self._legs += int(leg > 0)
        t += leg
        self.vehicle_km += self.net.dist_km[A, job.drop] * self.cfg.road_factor
        self._push(t, EV_VEH_DROP, v)

    def _vehicle_drop(self, v):
        job = self.v_job[v]
        B = job.drop
        self.v_pos[v] = B
        planned = job.k if job.pickup is not None else self.v_load[v]
        self.pending[B] -= planned
        put = int(min(self.v_load[v], self.cap[B] - self.inv[B]))
        self._touch(B)
        self.inv[B] += put
        self.v_load[v] -= put
        self.bikes_moved += put
        # A job that delivered nothing (the station filled up meanwhile) waits for the next
        # decision epoch: deciding again at once could repeat the same zero-time job forever.
        self._push(self.now + put * self.cfg.load_min_per_bike, EV_VEH_FREE, (v, put > 0))


# ---------------------------------------------------------------------------
# Building inputs from the project data
# ---------------------------------------------------------------------------

def build_network(capacity: pd.Series, stations_gbfs: pd.DataFrame, station_ids,
                  depots: list[dict] | None = None) -> Network:
    """`stations_gbfs` indexed by station id with lat / lon. Depots: dicts with lat, lon."""
    ids = np.asarray(sorted(station_ids))
    lat = stations_gbfs.loc[ids, "lat"].to_numpy(float)
    lon = stations_gbfs.loc[ids, "lon"].to_numpy(float)
    cap = capacity.loc[ids].to_numpy(int)
    is_depot = np.zeros(len(ids), dtype=bool)
    for i, dpt in enumerate(depots or []):
        ids = np.append(ids, -(i + 1))
        lat = np.append(lat, dpt["lat"])
        lon = np.append(lon, dpt["lon"])
        cap = np.append(cap, 10**6)
        is_depot = np.append(is_depot, True)
    return Network(ids=ids, capacity=cap, lat=lat, lon=lon, is_depot=is_depot)


def build_demand(trips: pd.DataFrame, net: Network, day: pd.Timestamp, day_start_hour: int,
                 horizon_min: float, latent_rentals: pd.DataFrame | None = None,
                 rng: np.random.Generator | None = None) -> DayDemand:
    """Real trips of `day` (pickup within the operating day) + sampled unobserved rentals.

    `latent_rentals`: columns station, ts. Each gets a destination and duration drawn
    from that station's real trips of the day (dropped if the station had none).
    """
    rng = rng or np.random.default_rng(0)
    pos = {sid: i for i, sid in enumerate(net.ids)}
    t0 = day + pd.Timedelta(hours=day_start_hour)
    t1 = t0 + pd.Timedelta(minutes=horizon_min)
    tr = trips[(trips["pickup_at"] >= t0) & (trips["pickup_at"] < t1)]
    tr = tr[tr["from_station"].isin(pos) & tr["to_station"].isin(pos)]
    rent_t = (tr["pickup_at"] - t0).dt.total_seconds().to_numpy() / 60
    dur = ((tr["dock_at"] - tr["pickup_at"]).dt.total_seconds().to_numpy() / 60).clip(0.5, None)
    origin = tr["from_station"].map(pos).to_numpy()
    dest = tr["to_station"].map(pos).to_numpy()
    latent = np.zeros(len(tr), dtype=bool)

    if latent_rentals is not None and len(latent_rentals):
        lr = latent_rentals[latent_rentals["station"].isin(pos)]
        by_origin = pd.DataFrame({"o": origin, "d": dest, "dur": dur}).groupby("o")
        pools = {o: (g["d"].to_numpy(), g["dur"].to_numpy()) for o, g in by_origin}
        lo, lt, ld, ldur = [], [], [], []
        for st, ts in zip(lr["station"].map(pos).to_numpy(), lr["ts"]):
            if st not in pools:
                continue
            dd, du = pools[st]
            j = rng.integers(len(dd))
            lo.append(st)
            lt.append((ts - t0).total_seconds() / 60)
            ld.append(dd[j])
            ldur.append(du[j])
        if lo:
            origin = np.concatenate([origin, lo])
            dest = np.concatenate([dest, ld])
            rent_t = np.concatenate([rent_t, lt])
            dur = np.concatenate([dur, ldur])
            latent = np.concatenate([latent, np.ones(len(lo), dtype=bool)])
    return DayDemand(rent_t=rent_t, origin=origin.astype(int), dest=dest.astype(int),
                     duration=dur, latent=latent)


def spread_vehicles(net: Network, n: int, weights: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Starting stations for n vehicles: k-means centres of the station map (weighted by activity)."""
    from sklearn.cluster import KMeans
    st = np.flatnonzero(~net.is_depot)
    X = np.c_[net.lat[st], net.lon[st]]
    km = KMeans(n_clusters=n, n_init=4, random_state=seed).fit(X, sample_weight=None if weights is None else weights[st])
    d = ((X[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(-1)
    return st[np.argmin(d, axis=0)]
