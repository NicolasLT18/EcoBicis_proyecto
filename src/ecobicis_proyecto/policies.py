"""Dispatch policies behind one interface (Phase 4).

A policy implements `decide(sim, vehicles) -> {vehicle: Job | None}` for the idle
vehicles it is given. It may read `sim.inv`, `sim.projected()` (inventory after the
jobs already committed), vehicle positions / loads and travel times.

* `NoVehicles`      – never dispatches.
* `ThresholdPolicy` – take bikes from the nearest station above 80 % full and bring
                      them to the nearest station below 20 %, aiming at half capacity.
* `UDFDispatch`     – the proposal: an alarm flags stations at risk of emptying /
                      filling within 2 h; among them, the (pickup, drop, k) that saves
                      the most expected lost trips per minute of vehicle time, valued
                      with each station's UDF *at the time the vehicle would arrive*.
                      With depots in the network, they act as unlimited sources / sinks.
"""

from __future__ import annotations

import numpy as np

from .sim import Job, Simulator
from .udf import StationUDF


class NoVehicles:
    name = "sin_vehiculos"

    def decide(self, sim: Simulator, vehicles):
        return {}


class ThresholdPolicy:
    name = "umbral"

    def __init__(self, low: float = 0.2, high: float = 0.8, target: float = 0.5, max_km: float = 6.0):
        self.low, self.high, self.target, self.max_km = low, high, target, max_km

    def decide(self, sim: Simulator, vehicles):
        net = sim.net
        st = ~net.is_depot
        proj = sim.projected().astype(float)
        fill = np.where(st, proj / np.maximum(sim.cap, 1), 0.5)
        jobs = {}
        for v in vehicles:
            pos, load = sim.v_pos[v], sim.v_load[v]
            lows = np.flatnonzero(st & (fill < self.low))
            if load > 0:
                if len(lows) == 0:
                    continue
                B = lows[np.argmin(net.dist_km[pos, lows])]
                jobs[v] = Job(drop=int(B))
                proj[B] += load
            else:
                highs = np.flatnonzero(st & (fill > self.high))
                if len(highs) == 0 or len(lows) == 0:
                    continue
                A = highs[np.argmin(net.dist_km[pos, highs])]
                if net.dist_km[pos, A] > self.max_km:
                    continue
                B = lows[np.argmin(net.dist_km[A, lows])]
                k = int(min(sim.cfg.vehicle_capacity,
                            proj[A] - self.target * sim.cap[A],
                            self.target * sim.cap[B] - proj[B]))
                if k <= 0:
                    continue
                jobs[v] = Job(pickup=int(A), k=k, drop=int(B))
                proj[A] -= k
                proj[B] += k
            fill = np.where(st, proj / np.maximum(sim.cap, 1), 0.5)
        return jobs


class UDFDispatch:
    """UDF-valued dispatch. `udfs[i]` is the day's StationUDF of network node i (None for depots)."""

    name = "udf"

    def __init__(self, udfs: list[StationUDF | None], step_min: float = 5.0, alarm_horizon_min: float = 120,
                 alarm_threshold: float = 0.4, max_candidates: int = 30, max_km: float = 6.0,
                 min_value: float = 0.5, look_ahead_min: float = 180, zones=None):
        """`zones` (a ZonePlan) switches on the zonal variant: every job of a vehicle must pick
        up or drop in its home zone, so the fleet cannot drift into one part of the city."""
        self.udfs = udfs
        self.zones = zones
        self.dt = step_min
        self.alarm_steps = int(alarm_horizon_min / step_min)
        self.n_ahead = int(look_ahead_min / step_min)
        self.threshold = alarm_threshold
        self.max_candidates = max_candidates
        self.max_km = max_km
        self.min_value = min_value
        self._cache: dict = {}
        self._cache_step = None
        self._cand_block = None
        self._cand = ([], [], [])
        self.name = "udf" if zones is None else "udf_zonas"

    # forward distributions from the projected state, cached per (node, state) for the
    # current step only: entries of past steps are never read again, so they are dropped
    # (keeping them made each worker grow to several GB over a day).
    def _dist(self, s: int, state: int, step: int) -> np.ndarray:
        if step != self._cache_step:
            self._cache.clear()
            self._cache_step = step
        key = (s, state)
        d = self._cache.get(key)
        if d is None:
            d = self.udfs[s].forward(state, step, self.n_ahead)
            self._cache[key] = d
        return d

    def _gain(self, s, state, step_now, offset_min, ks):
        u = self.udfs[s]
        if u is None:                                    # depot: no penalty
            return np.zeros(len(ks))
        m = min(int(round(offset_min / self.dt)), self.n_ahead)
        d = self._dist(s, state, step_now)[m]
        return u.gains_at(d, step_now + m, ks)

    def candidates(self, sim: Simulator, proj: np.ndarray, step_now: int):
        pick, drop = [], []
        for s in range(sim.net.n):
            u = self.udfs[s]
            if u is None:
                continue
            d = self._dist(s, int(proj[s]), step_now)[: self.alarm_steps + 1]
            p_full, p_empty = d[:, -1].max(), d[:, 0].max()
            if p_full >= self.threshold and proj[s] > 0:
                pick.append((p_full, s))
            if p_empty >= self.threshold and proj[s] < sim.cap[s]:
                drop.append((p_empty, s))
        pick, drop = self._top(pick), self._top(drop)
        depots = list(np.flatnonzero(sim.net.is_depot))
        return pick, drop, depots

    def _top(self, scored):
        """Most at-risk stations system-wide, plus (zonal variant) the most at risk of each zone."""
        ranked = [s for _, s in sorted(scored, reverse=True)]
        keep = set(ranked[: self.max_candidates])
        if self.zones is not None:
            seen: dict = {}
            for s in ranked:
                z = self.zones.zone_of[s]
                if seen.get(z, 0) < self.zones.per_zone_candidates:
                    keep.add(s)
                    seen[z] = seen.get(z, 0) + 1
        return [s for s in ranked if s in keep]

    def decide(self, sim: Simulator, vehicles):
        if self.zones is not None:
            self.zones.update(sim, self)
        step_now = int(sim.now // self.dt)
        proj = sim.projected().copy()
        dep = sim.net.is_depot
        proj[dep] = sim.inv[dep]                         # depot stock (projected() clips at "capacity")
        # The alarm scan over all stations is refreshed once per decision interval; vehicles
        # freed in between reuse that candidate list (with the current inventories).
        block = int(sim.now // sim.cfg.decision_interval_min)
        if self._cand_block != block:
            self._cand = self.candidates(sim, proj, step_now)
            self._cand_block = block
        pick, drop, depots = self._cand
        pick = [s for s in pick if proj[s] > 0]
        drop = [s for s in drop if proj[s] < sim.cap[s]]
        sources = pick + [d for d in depots if proj[d] > 0]
        sinks = drop + depots
        if not drop and not pick:
            return {}
        jobs = {}
        for v in sorted(vehicles):
            home = None if self.zones is None or not self.zones.restrict else int(self.zones.vehicle_zone[v])
            best = self._best_job(sim, v, home, sources, sinks, proj, step_now)
            if best is None and home is not None and self.zones.lend:
                best = self._best_job(sim, v, None, sources, sinks, proj, step_now)   # help next door
            if best is not None:
                job = best[2]
                jobs[v] = job
                if job.pickup is not None:
                    proj[job.pickup] -= job.k
                    proj[job.drop] += job.k
                else:
                    proj[job.drop] += int(sim.v_load[v])
                if not dep[job.drop]:
                    proj[job.drop] = min(proj[job.drop], sim.cap[job.drop])
        return jobs

    def _best_job(self, sim, v, home, sources, sinks, proj, step_now):
        """Best (score, value, Job) for vehicle v; with `home`, the job must touch that zone."""
        dep = sim.net.is_depot
        zone_of = None if home is None else self.zones.zone_of
        cap_v = sim.cfg.vehicle_capacity
        lm = sim.cfg.load_min_per_bike
        pos, load = int(sim.v_pos[v]), int(sim.v_load[v])
        best = None                                  # (score, value, Job)

        def room_now(B):
            # a planned pickup has not freed docks yet: count only docks free now and after plans
            return sim.cap[B] - max(proj[B], sim.inv[B])

        if load > 0:
            for B in sinks:
                if home is not None and not dep[B] and zone_of[B] != home:
                    continue
                free = load if dep[B] else int(min(load, room_now(B)))
                if free <= 0 or sim.net.dist_km[pos, B] > self.max_km * 2:
                    continue
                tB = sim.travel_min(pos, B) + free * lm
                val = float(self._gain(B, int(proj[B]), step_now, tB, np.array([free]))[0])
                score = val / max(tB, 1.0)
                if val > self.min_value and (best is None or score > best[0]):
                    best = (score, val, Job(drop=int(B), value=val))
        room = cap_v - load
        if room > 0:
            near = [A for A in sources if sim.net.dist_km[pos, A] <= self.max_km]
            for A in near:
                tA = sim.travel_min(pos, A)
                stockA = int(min(proj[A], sim.inv[A]))
                for B in sinks:
                    if B == A or (dep[A] and dep[B]) or sim.net.dist_km[A, B] > self.max_km:
                        continue
                    if home is not None and zone_of[A] != home and zone_of[B] != home:
                        continue
                    freeB = 10**6 if dep[B] else int(room_now(B))
                    kmax = min(room, stockA, freeB)
                    if kmax <= 0:
                        continue
                    ks = np.unique(np.minimum([5, 10, 15, 20, kmax], kmax))
                    ks = ks[ks > 0]
                    tA_k = tA + ks * lm
                    tB_k = tA_k + sim.travel_min(A, B, sim.now + tA) + ks * lm
                    # value of each k at its own arrival times
                    val = np.array([self._gain(A, stockA, step_now, float(tA_k[j]), -ks[j:j + 1])[0]
                                    + self._gain(B, int(proj[B]), step_now, float(tB_k[j]), ks[j:j + 1])[0]
                                    for j in range(len(ks))])
                    score = val / np.maximum(tB_k, 1.0)
                    i = int(np.argmax(score))
                    if val[i] > self.min_value and (best is None or score[i] > best[0]):
                        best = (float(score[i]), float(val[i]),
                                Job(pickup=int(A), k=int(ks[i]), drop=int(B), value=float(val[i])))
        return best


def build_station_udfs(net, forecaster, day, n_slots: int, cfg: dict, step_min: float = 5.0):
    """One StationUDF per network node for the whole operating day (None for depots)."""
    u_cfg, slot = cfg["udf"], cfg["time"]["slot_minutes"]
    out = []
    for sid, C, is_dep in zip(net.ids, net.capacity, net.is_depot):
        if is_dep:
            out.append(None)
            continue
        lam, mu = forecaster.rates(int(sid), day, 0, n_slots)
        out.append(StationUDF(int(C), lam, mu, slot_minutes=slot, substep_minutes=step_min,
                              p=u_cfg["penalty_lost_rental"], h=u_cfg["penalty_lost_return"]))
    return out


class ZonePlan:
    """Home zone of each vehicle, for the zonal UDF dispatch.

    Vehicles per zone = `minimum` each + the rest in proportion to the zone's need. Need is
    the expected lost trips of the zone's stations with no vehicles, from the UDF:
    * at 05:00 from the starting stock (whole day), and, when `block_hours` is given,
    * again at the start of each block from the simulated stock (rest of that block).
    On re-allocation, vehicles of zones over quota are handed to the nearest zones under quota.
    """

    def __init__(self, zone_of: np.ndarray, n_zones: int, n_vehicles: int, minimum: int = 2,
                 lend: bool = False, block_hours: list[float] | None = None, day_start_hour: float = 5,
                 per_zone_candidates: int = 8, centres: np.ndarray | None = None, restrict: bool = True):
        """`restrict=False` keeps only the per-zone candidate lists (a control: no home zones)."""
        self.zone_of = np.asarray(zone_of)
        self.n_zones, self.n_vehicles, self.minimum = n_zones, n_vehicles, minimum
        self.lend = lend
        self.restrict = restrict
        self.blocks = [60 * (h - day_start_hour) for h in (block_hours or [])]
        self.per_zone_candidates = per_zone_candidates
        self.centres = centres
        self.vehicle_zone = np.zeros(n_vehicles, dtype=int)
        self.history: list[tuple[float, np.ndarray]] = []
        self._next_block = 0

    def initial(self, udfs, stock: np.ndarray, step_min: float = 5.0) -> np.ndarray:
        """Allocation at 05:00: need over the whole day, or over the first block when re-allocating."""
        first = [b for b in self.blocks if b > 0]
        n_steps = int(first[0] // step_min) if first else None
        quota = allocate_vehicles(self._need(udfs, stock, 0, n_steps), self.n_vehicles, self.minimum)
        self.vehicle_zone = np.repeat(np.arange(self.n_zones), quota)
        self.history.append((0.0, quota))
        while self._next_block < len(self.blocks) and self.blocks[self._next_block] <= 0:
            self._next_block += 1
        return self.vehicle_zone

    def _need(self, udfs, stock, step, n_steps):
        need = np.zeros(self.n_zones)
        for s, u in enumerate(udfs):
            if u is None or self.zone_of[s] < 0:
                continue
            i = int(min(max(stock[s], 0), u.capacity))
            if n_steps is None:
                cost = u.V[step, i]
            else:                                         # expected lost trips in [step, step + n]
                end = min(step + n_steps, u.n_steps)
                cost = u.V[step, i] - float(u.forward(i, step, end - step)[-1] @ u.V[end])
            need[self.zone_of[s]] += cost
        return need

    def update(self, sim: Simulator, policy) -> None:
        if self._next_block >= len(self.blocks) or sim.now < self.blocks[self._next_block]:
            return
        start = self.blocks[self._next_block]
        self._next_block += 1
        end = self.blocks[self._next_block] if self._next_block < len(self.blocks) else sim.cfg.horizon_min
        step = int(sim.now // policy.dt)
        need = self._need(policy.udfs, sim.inv, step, int((end - start) // policy.dt))
        quota = allocate_vehicles(need, self.n_vehicles, self.minimum)
        self.vehicle_zone = reassign(self.vehicle_zone, quota, sim.v_pos, self.zone_of, sim.net.dist_km)
        self.history.append((sim.now, quota))


def reassign(vehicle_zone: np.ndarray, quota: np.ndarray, pos: np.ndarray, zone_of: np.ndarray,
             dist_km: np.ndarray) -> np.ndarray:
    """New home zones meeting `quota`. Only vehicles of zones over quota change zone, one at a
    time: the vehicle (of any over-quota zone) currently closest to a zone under quota."""
    vz = vehicle_zone.copy()
    count = np.bincount(vz, minlength=len(quota))
    while True:
        under = np.flatnonzero(count < quota)
        if len(under) == 0:
            break
        over = np.flatnonzero(count > quota)
        cand = [v for v in range(len(vz)) if vz[v] in over]
        # distance from each candidate vehicle to the nearest station of each under-quota zone
        best = None
        for z in under:
            members = np.flatnonzero(zone_of == z)
            for v in cand:
                d = dist_km[pos[v], members].min()
                if best is None or d < best[0]:
                    best = (d, v, z)
        _, v, z = best
        count[vz[v]] -= 1
        count[z] += 1
        vz[v] = z
    return vz


def allocate_vehicles(need: np.ndarray, n_vehicles: int, minimum: int = 2) -> np.ndarray:
    """Vehicles per zone: `minimum` each, the rest in proportion to need (largest remainder)."""
    need = np.clip(np.asarray(need, dtype=float), 0, None)
    nz = len(need)
    if n_vehicles < minimum * nz:
        raise ValueError(f"{n_vehicles} vehicles cannot give {minimum} to each of {nz} zones")
    out = np.full(nz, minimum, dtype=int)
    rest = n_vehicles - out.sum()
    share = need / need.sum() * rest if need.sum() > 0 else np.full(nz, rest / nz)
    out += np.floor(share).astype(int)
    left = n_vehicles - out.sum()
    out[np.argsort(-(share - np.floor(share)))[:left]] += 1
    return out
