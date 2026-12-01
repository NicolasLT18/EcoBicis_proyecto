"""Station inventory reconstruction from trip records (Phase 1).

Ecobici does not publish how many bikes each station holds, but every trip carries a
bike ID. Following each bike from trip to trip:

* if a bike is docked at A and its next trip starts at A, it sat at A the whole time;
* if its next trip starts at B != A, the operator moved it (a "move"). We only know
  the window [docked at A, next pickup at B]. By default the bike leaves A and
  appears at B halfway through the gap, at most `move_offset_max_hours` after
  docking / before the next pickup (same rule as `markov_buenavista_simple`);
* with `enforce_capacity`, whenever the reconstructed inventory at A would exceed
  its dock count and a bike waiting to be moved is docked there, that bike's
  removal is pulled forward to that moment. This removes most of the over-capacity
  hours the midpoint rule produced at Buenavista (271 was above capacity 21% of the
  hours) without changing any user event.

Outputs
-------
`reconstruct()` returns an `Inventory` with
* `events`:  every inventory change (station, ts, delta, kind),
* `moves`:   one row per operator-moved bike with its window and estimated times,
* `initial`: bikes per station at the start of the period,
* `slots`:   per station and time slot, inventory at the slot start, user pickups and
             returns, operator moves in/out, and minutes spent empty / full. This is
             the table the censored rate estimation (Phase 2) needs.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import cargar_capacidades, cargar_viajes_raw, limpiar_viajes

KIND_PICKUP, KIND_RETURN, KIND_REMOVAL, KIND_DELIVERY, KIND_APPEAR, KIND_RETIRE = range(6)
KIND_COLUMNS = {KIND_PICKUP: "pickups", KIND_RETURN: "returns", KIND_REMOVAL: "removals",
                KIND_DELIVERY: "deliveries", KIND_APPEAR: "appears", KIND_RETIRE: "retirements"}
# At equal timestamps, process bikes leaving before bikes arriving.
_TIE_ORDER = {KIND_PICKUP: 0, KIND_REMOVAL: 1, KIND_RETIRE: 1, KIND_RETURN: 2, KIND_DELIVERY: 3, KIND_APPEAR: 4}


@dataclass
class Inventory:
    events: pd.DataFrame
    moves: pd.DataFrame
    initial: pd.Series
    capacity: pd.Series
    start: pd.Timestamp
    end: pd.Timestamp

    def slots(self, slot_minutes: int = 15) -> pd.DataFrame:
        return station_slots(self.events, self.initial, self.capacity, self.start, self.end, slot_minutes)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_trips(cfg: dict) -> pd.DataFrame:
    """All trips in the configured files (no duration filter), minimal columns."""
    frames = [limpiar_viajes(cargar_viajes_raw(path)) for path in cfg["data"]["trip_files"]]
    v = pd.concat(frames, ignore_index=True)
    v = v.dropna(subset=["Ciclo_Estacion_Retiro", "Ciclo_Estacion_Arribo"])
    out = pd.DataFrame({
        "bike": v["Bici"].to_numpy(),
        "from_station": v["Ciclo_Estacion_Retiro"].astype(int).to_numpy(),
        "to_station": v["Ciclo_Estacion_Arribo"].astype(int).to_numpy(),
        "pickup_at": v["Fecha_Hora_Retiro"].to_numpy(),
        "dock_at": v["Fecha_Hora_Arribo"].to_numpy(),
    })
    return out.sort_values(["bike", "pickup_at"], ignore_index=True)


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

def extract_moves(trips: pd.DataFrame, offset_max_hours: float = 2.0) -> pd.DataFrame:
    """One row per operator move: a bike docked at A whose next pickup is at B != A.

    `trips` must be sorted by bike and pickup time (as `load_trips` returns).
    """
    t = trips
    same_bike = t["bike"].shift(-1).eq(t["bike"])
    next_station = t["from_station"].shift(-1)
    next_pickup = t["pickup_at"].shift(-1)
    moved = same_bike & next_station.ne(t["to_station"])
    m = pd.DataFrame({
        "bike": t.loc[moved, "bike"],
        "from_station": t.loc[moved, "to_station"],
        "to_station": next_station[moved].astype(int),
        "docked_at": t.loc[moved, "dock_at"],
        "next_pickup_at": next_pickup[moved],
    }).reset_index(drop=True)
    gap = m["next_pickup_at"] - m["docked_at"]
    # A few bikes are picked up again before their previous trip ended (clock noise): keep order sane.
    gap = gap.clip(lower=pd.Timedelta(0))
    offset = (gap / 2).clip(upper=pd.Timedelta(hours=offset_max_hours))
    m["gap_min"] = gap.dt.total_seconds() / 60
    m["removed_at"] = m["docked_at"] + offset
    # Deliver strictly before the next pickup: with overlapping trips (gap 0) the delivery
    # would otherwise tie with the pickup, and pickups are applied first at equal times.
    m["delivered_at"] = m["next_pickup_at"] - offset.clip(lower=pd.Timedelta(seconds=1))
    return m


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def _first_appearances(trips: pd.DataFrame, start: pd.Timestamp, appear_lead: pd.Timedelta,
                       capacity: pd.Series | None = None):
    """Bikes present at the start, and bikes that enter service later (new / back from repair).

    A bike whose first pickup is on the first day counts as docked there at the start,
    up to the station's capacity (earliest first pickups first). The rest, like bikes
    first seen on later days, are placed `appear_lead` before their first pickup.
    """
    first = trips.groupby("bike", sort=False).head(1)
    first = first[first["pickup_at"] >= start].sort_values("pickup_at")
    at_start = (first["pickup_at"] < start + pd.Timedelta(days=1)).to_numpy().copy()
    if capacity is not None:
        rank = first.groupby("from_station").cumcount().to_numpy()
        cap = first["from_station"].map(capacity).fillna(np.inf).to_numpy()
        at_start = at_start & (rank < cap)
    initial = first.loc[at_start, "from_station"].value_counts()
    later = first.loc[~at_start]
    appear = pd.DataFrame({
        "station": later["from_station"].to_numpy(),
        "ts": (later["pickup_at"] - appear_lead).to_numpy(),
        "delta": 1,
        "kind": KIND_APPEAR,
        "move_id": -1,
    })
    return initial, appear


def _docked_before(trips: pd.DataFrame, moves: pd.DataFrame, data_start: pd.Timestamp,
                   offset: pd.Timedelta) -> pd.Series:
    """Bikes first seen before `data_start` (stray old trips) that are docked at `data_start`.

    `_first_appearances` only knows bikes whose first pickup is in the replay; without this,
    such a bike's later pickups would drive its station below zero. A bike in a user's or
    the operator's hands at `data_start` is left out: the in-period return / delivery adds it.
    """
    first_pick = trips.groupby("bike")["pickup_at"].transform("min")
    pre = trips[(first_pick < data_start) & (trips["pickup_at"] < data_start)]
    last = pre.groupby("bike", sort=False).tail(1)
    last = last[last["dock_at"] < data_start]
    if last.empty:
        return pd.Series(dtype=int)
    station = last.set_index("bike")["to_station"].astype(float)
    mv = moves.set_index(["bike", "docked_at"])
    key = pd.MultiIndex.from_arrays([last["bike"], last["dock_at"]])
    found = key.isin(mv.index)
    if found.any():
        m = mv.loc[key[found]]
        removed = (m["removed_at"] < data_start).to_numpy()
        delivered = (m["delivered_at"] < data_start).to_numpy()
        bikes = last["bike"].to_numpy()[found]
        station.loc[bikes[removed & delivered]] = m["to_station"].to_numpy()[removed & delivered]
        station.loc[bikes[removed & ~delivered]] = np.nan            # on a truck at data_start
    # bikes with no later trip retire `offset` after their last docking
    n_after = trips[trips["pickup_at"] >= data_start].groupby("bike").size()
    retired = (~station.index.isin(n_after.index)) & (last.set_index("bike")["dock_at"] + offset < data_start)
    station[retired] = np.nan
    return station.dropna().astype(int).value_counts()


def _retirements(trips: pd.DataFrame, end: pd.Timestamp, offset: pd.Timedelta,
                 min_idle: pd.Timedelta = pd.Timedelta(days=1)) -> pd.DataFrame:
    """Bikes whose last trip ends well before the period end left service (repair, storage).

    Without this they would sit at their last station forever and inflate its inventory.
    They are removed `offset` after their last docking.
    """
    last = trips.groupby("bike", sort=False).tail(1)
    last = last[last["dock_at"] < end - min_idle]
    return pd.DataFrame({
        "station": last["to_station"].to_numpy(),
        "ts": (last["dock_at"] + offset).to_numpy(),
        "delta": -1,
        "kind": KIND_RETIRE,
        "move_id": -1,
    })


def _build_events(trips: pd.DataFrame, moves: pd.DataFrame, appear: pd.DataFrame,
                  retire: pd.DataFrame | None = None) -> pd.DataFrame:
    move_ids = np.arange(len(moves))
    parts = [
        pd.DataFrame({"station": trips["from_station"], "ts": trips["pickup_at"], "delta": -1,
                      "kind": KIND_PICKUP, "move_id": -1}),
        pd.DataFrame({"station": trips["to_station"], "ts": trips["dock_at"], "delta": 1,
                      "kind": KIND_RETURN, "move_id": -1}),
        pd.DataFrame({"station": moves["from_station"], "ts": moves["removed_at"], "delta": -1,
                      "kind": KIND_REMOVAL, "move_id": move_ids}),
        pd.DataFrame({"station": moves["to_station"], "ts": moves["delivered_at"], "delta": 1,
                      "kind": KIND_DELIVERY, "move_id": move_ids}),
        appear,
        retire if retire is not None else appear.iloc[:0],
    ]
    ev = pd.concat([x for x in parts if len(x)], ignore_index=True)
    ev["ts"] = pd.to_datetime(ev["ts"])
    ev["station"] = ev["station"].astype(int)
    ev["delta"] = ev["delta"].astype(np.int8)
    ev["kind"] = ev["kind"].astype(np.int8)
    ev["_tie"] = ev["kind"].map(_TIE_ORDER).astype(np.int8)
    ev = ev.sort_values(["station", "ts", "_tie"], ignore_index=True).drop(columns="_tie")
    return ev


def _over_capacity_stations(ev: pd.DataFrame, initial: pd.Series, capacity: pd.Series) -> np.ndarray:
    inv = ev.groupby("station")["delta"].cumsum() + ev["station"].map(initial).fillna(0).to_numpy()
    over = inv.to_numpy() > ev["station"].map(capacity).fillna(np.inf).to_numpy()
    return np.unique(ev.loc[over, "station"].to_numpy())


def _enforce_capacity(ev: pd.DataFrame, moves: pd.DataFrame, initial: pd.Series,
                      capacity: pd.Series) -> pd.DataFrame:
    """Pull pending removals forward so inventory stays ≤ capacity where possible.

    For each station that ever exceeds capacity, replay its events in time order.
    Bikes that will later be moved away are "pending" from the moment they dock. When
    a return pushes the inventory above C, the pending bike with the earliest scheduled
    removal is removed right then. Only removal times change.
    """
    # Where each moved bike docked at its origin: the return event just before its removal.
    # A moved bike's dock time is `moves.docked_at` at `moves.from_station`.
    new_removal = moves["removed_at"].to_numpy().copy()
    docked = moves["docked_at"].to_numpy()
    by_station = {s: g for s, g in moves.reset_index().groupby("from_station")}

    for station in _over_capacity_stations(ev, initial, capacity):
        C = capacity.get(station, np.inf)
        sev = ev[ev["station"] == station]
        mv = by_station.get(station)
        # pending bikes become available at their dock time
        if mv is not None:
            mv_order = mv.sort_values("docked_at")
            arrivals = list(zip(mv_order["docked_at"].to_numpy(), mv_order["removed_at"].to_numpy(),
                                mv_order["index"].to_numpy()))
        else:
            arrivals = []
        a = 0
        heap: list[tuple] = []
        done: set[int] = set()
        inv = int(initial.get(station, 0))
        for ts, delta, kind, move_id in zip(sev["ts"].to_numpy(), sev["delta"].to_numpy(),
                                            sev["kind"].to_numpy(), sev["move_id"].to_numpy()):
            while a < len(arrivals) and arrivals[a][0] <= ts:
                heapq.heappush(heap, (arrivals[a][1], arrivals[a][2]))
                a += 1
            if kind == KIND_REMOVAL:
                if move_id in done:
                    continue           # already pulled forward
                done.add(int(move_id))
                inv -= 1
                continue
            inv += int(delta)
            while inv > C and heap:
                _, mid = heapq.heappop(heap)
                if mid in done:
                    continue
                done.add(int(mid))
                new_removal[mid] = max(ts, docked[mid])
                inv -= 1

    moves = moves.copy()
    moves["removed_at"] = new_removal
    return moves


def reconstruct(cfg: dict, trips: pd.DataFrame | None = None) -> Inventory:
    """Reconstruct inventory for every station over the configured period."""
    data_cfg, inv_cfg = cfg["data"], cfg["inventory"]
    start, end = pd.Timestamp(data_cfg["start"]), pd.Timestamp(data_cfg["end"])
    if trips is None:
        trips = load_trips(cfg)
    capacity = cargar_capacidades(data_cfg["gbfs_file"])

    offset_max = inv_cfg.get("move_offset_max_hours", 2)
    moves = extract_moves(trips, offset_max)
    offset = pd.Timedelta(hours=offset_max)
    # Replay from the start of the data, not from the configured start, so bikes already
    # in service before `start` are where they should be when the period begins. A few
    # stray trips with very old pickups (e.g. bikes kept for months) are ignored when
    # choosing that start.
    data_start = min(start, trips["pickup_at"].quantile(0.001).normalize())
    initial, appear = _first_appearances(trips, data_start, offset, capacity)
    initial = initial.add(_docked_before(trips, moves, data_start, offset), fill_value=0).astype(int)
    retire = _retirements(trips, end, offset)

    def in_period(ev):
        return ev[(ev["ts"] >= data_start) & (ev["ts"] < end)].reset_index(drop=True)

    events = in_period(_build_events(trips, moves, appear, retire))
    if inv_cfg.get("enforce_capacity", True):
        moves = _enforce_capacity(events, moves, initial, capacity)
        events = in_period(_build_events(trips, moves, appear, retire))
    if data_start < start:
        before = events["ts"] < start
        carried = initial.add(events.loc[before].groupby("station")["delta"].sum(), fill_value=0)
        initial = carried.clip(lower=0).astype(int)
        events = events.loc[~before].reset_index(drop=True)
    return Inventory(events=events, moves=moves, initial=initial, capacity=capacity, start=start, end=end)


# ---------------------------------------------------------------------------
# Per-slot table
# ---------------------------------------------------------------------------

def station_slots(events: pd.DataFrame, initial: pd.Series, capacity: pd.Series,
                  start: pd.Timestamp, end: pd.Timestamp, slot_minutes: int = 15) -> pd.DataFrame:
    """Per station and slot: inventory at slot start, flows, and minutes empty / full."""
    freq = f"{slot_minutes}min"
    stations = np.unique(np.concatenate([events["station"].unique(), initial.index.to_numpy()]))
    slot_starts = pd.date_range(start, end, freq=freq, inclusive="left")

    ticks = pd.DataFrame({
        "station": np.repeat(stations, len(slot_starts)),
        "ts": np.tile(slot_starts.to_numpy(), len(stations)),
        "delta": np.int8(0),
        "kind": np.int8(-1),
    })
    ev = pd.concat([ticks, events[["station", "ts", "delta", "kind"]]], ignore_index=True)
    ev["_tie"] = (ev["kind"] >= 0).astype(np.int8)    # ticks first at equal timestamps
    ev = ev.sort_values(["station", "ts", "_tie"], ignore_index=True)

    inv = ev.groupby("station")["delta"].cumsum().to_numpy() + \
        ev["station"].map(initial).fillna(0).to_numpy()
    nxt = ev.groupby("station")["ts"].shift(-1).fillna(end)
    dur = (nxt - ev["ts"]).dt.total_seconds().to_numpy() / 60
    cap = ev["station"].map(capacity).to_numpy(dtype=float)

    ev["slot"] = ev["ts"].dt.floor(freq)
    ev["inv"] = inv
    # The reconstruction only estimates when operator moves happened. If the next user
    # event after a stretch the reconstruction calls "empty" is a pickup (or after a
    # "full" stretch is a return), the station evidently was not empty (full): a move
    # happened earlier than estimated. Those stretches don't count as censored time.
    real_kind = ev["kind"].where(ev["kind"].isin([KIND_PICKUP, KIND_RETURN]))
    next_real = real_kind.groupby(ev["station"]).shift(-1)
    next_real = next_real.groupby(ev["station"]).bfill().to_numpy()
    ev["min_empty"] = np.where((inv <= 0) & (next_real != KIND_PICKUP), dur, 0.0)
    ev["min_full"] = np.where((inv >= cap) & (next_real != KIND_RETURN), dur, 0.0)
    for kind, name in KIND_COLUMNS.items():
        ev[name] = (ev["kind"] == kind).astype(np.int32)

    g = ev.groupby(["station", "slot"])
    out = g[list(KIND_COLUMNS.values()) + ["min_empty", "min_full"]].sum()
    out.insert(0, "inv_start", ev.loc[ev["kind"] == -1].set_index(["station", "slot"])["inv"])
    out.insert(1, "capacity", out.index.get_level_values("station").map(capacity))
    return out.reset_index()


def capacity_report(slots: pd.DataFrame) -> pd.DataFrame:
    """Share of slots whose starting inventory is below 0 or above capacity, per station."""
    s = slots.dropna(subset=["capacity"])
    rep = s.assign(over=s["inv_start"] > s["capacity"], neg=s["inv_start"] < 0) \
           .groupby("station")[["over", "neg"]].mean()
    return rep.sort_values("over", ascending=False)
