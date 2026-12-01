import pandas as pd
import pytest

from ecobicis_proyecto.inventory import (
    _build_events, _enforce_capacity, extract_moves, station_slots,
)

T = pd.Timestamp


def trips_df(rows):
    df = pd.DataFrame(rows, columns=["bike", "from_station", "to_station", "pickup_at", "dock_at"])
    df["pickup_at"] = pd.to_datetime(df["pickup_at"])
    df["dock_at"] = pd.to_datetime(df["dock_at"])
    return df.sort_values(["bike", "pickup_at"], ignore_index=True)


TRIPS = trips_df([
    # bike 1 stays at station 2 between trips
    (1, 1, 2, "2026-09-01 08:00", "2026-09-01 08:20"),
    (1, 2, 1, "2026-09-01 09:00", "2026-09-01 09:20"),
    # bike 2 docks at 2, next pickup at 3 -> operator move
    (2, 1, 2, "2026-09-01 08:00", "2026-09-01 08:10"),
    (2, 3, 1, "2026-09-01 12:00", "2026-09-01 12:15"),
])


def test_extract_moves_finds_operator_move_and_caps_offset():
    m = extract_moves(TRIPS, offset_max_hours=1)
    assert len(m) == 1
    row = m.iloc[0]
    assert (row.bike, row.from_station, row.to_station) == (2, 2, 3)
    assert row.removed_at == T("2026-09-01 09:10")     # docked 08:10 + 1 h cap
    assert row.delivered_at == T("2026-09-01 11:00")   # next pickup 12:00 − 1 h cap
    assert row.gap_min == pytest.approx(230)


def test_slots_track_inventory_and_empty_minutes():
    moves = extract_moves(TRIPS, offset_max_hours=1)
    ev = _build_events(TRIPS, moves, pd.DataFrame(columns=["station", "ts", "delta", "kind", "move_id"]))
    initial = pd.Series({1: 2})                      # both bikes start at station 1
    capacity = pd.Series({1: 5, 2: 5, 3: 5})
    sl = station_slots(ev, initial, capacity, T("2026-09-01 07:00"), T("2026-09-01 13:00"), 60)
    s2 = sl[sl.station == 2].set_index("slot")
    assert s2.loc[T("2026-09-01 08:00"), "returns"] == 2
    assert s2.loc[T("2026-09-01 09:00"), "inv_start"] == 2
    assert s2.loc[T("2026-09-01 10:00"), "inv_start"] == 0     # one rented 09:00, one removed 09:10
    assert s2.loc[T("2026-09-01 09:00"), "removals"] == 1
    s1 = sl[sl.station == 1].set_index("slot")
    assert s1.loc[T("2026-09-01 07:00"), "min_empty"] == 0
    # both bikes leave at 08:00, bike 1 returns at 09:20
    assert s1.loc[T("2026-09-01 08:00"), "min_empty"] == pytest.approx(60)
    assert s1.loc[T("2026-09-01 09:00"), "min_empty"] == pytest.approx(20)
    s3 = sl[sl.station == 3].set_index("slot")
    assert s3.loc[T("2026-09-01 11:00"), "deliveries"] == 1


def test_enforce_capacity_pulls_pending_removal_forward():
    trips = trips_df([
        (1, 1, 2, "2026-09-01 08:00", "2026-09-01 08:10"),   # will be moved from 2 to 3
        (1, 3, 1, "2026-09-01 14:00", "2026-09-01 14:10"),
        (2, 1, 2, "2026-09-01 08:30", "2026-09-01 08:40"),   # fills station 2 beyond capacity 1
        (2, 2, 1, "2026-09-01 15:00", "2026-09-01 15:10"),
    ])
    moves = extract_moves(trips, offset_max_hours=2)
    assert moves.iloc[0].removed_at == T("2026-09-01 10:10")
    ev = _build_events(trips, moves, pd.DataFrame(columns=["station", "ts", "delta", "kind", "move_id"]))
    fixed = _enforce_capacity(ev, moves, initial=pd.Series({1: 2}), capacity=pd.Series({1: 5, 2: 1, 3: 5}))
    assert fixed.iloc[0].removed_at == T("2026-09-01 08:40")


def test_retired_bike_leaves_its_last_station():
    from ecobicis_proyecto.inventory import _retirements
    trips = trips_df([
        (1, 1, 2, "2026-09-01 08:00", "2026-09-01 08:10"),   # never seen again
        (2, 1, 2, "2026-09-05 08:00", "2026-09-05 08:10"),   # docked on the last day: stays
    ])
    r = _retirements(trips, end=T("2026-09-05 12:00"), offset=pd.Timedelta(hours=2))
    assert len(r) == 1
    assert (r.iloc[0].station, r.iloc[0].ts, r.iloc[0].delta) == (2, T("2026-09-01 10:10"), -1)


def test_initial_stock_is_capped_at_capacity():
    from ecobicis_proyecto.inventory import _first_appearances
    trips = trips_df([(b, 7, 1, f"2026-09-01 0{b}:00", f"2026-09-01 0{b}:30") for b in range(5, 9)])
    initial, appear = _first_appearances(trips, T("2026-09-01"), pd.Timedelta(hours=2),
                                         capacity=pd.Series({7: 3}))
    assert initial[7] == 3
    assert len(appear) == 1 and appear.iloc[0].ts == T("2026-09-01 06:00")   # last bike: 08:00 − 2 h


def test_empty_stretch_contradicted_by_pickup_is_not_censored():
    # Reconstruction says station 1 is empty (no initial stock), but a user picks up there.
    trips = trips_df([(1, 1, 2, "2026-09-01 08:30", "2026-09-01 08:40")])
    ev = _build_events(trips, extract_moves(trips), pd.DataFrame(columns=["station", "ts", "delta", "kind", "move_id"]))
    sl = station_slots(ev, pd.Series(dtype=int), pd.Series({1: 5, 2: 5}),
                       T("2026-09-01 08:00"), T("2026-09-01 10:00"), 60)
    s1 = sl[sl.station == 1].set_index("slot")
    # 08:00–08:30 is contradicted by the pickup; 08:30–09:00 (after it) counts
    assert s1.loc[T("2026-09-01 08:00"), "min_empty"] == pytest.approx(30)
    assert s1.loc[T("2026-09-01 09:00"), "min_empty"] == pytest.approx(60)     # after it: genuinely empty


def test_bikes_in_service_before_start_are_carried_in():
    from ecobicis_proyecto.config import load_config
    from ecobicis_proyecto.inventory import reconstruct
    trips = trips_df([
        (1, 1, 2, "2026-09-01 08:00", "2026-09-01 08:10"),   # docked at 2 before the period starts
        (1, 2, 1, "2026-09-03 09:00", "2026-09-03 09:10"),   # rented from 2 inside the period
    ] + [(b, 3, 3, "2026-09-01 07:00", "2026-09-01 07:05") for b in range(10, 2010)])  # bulk: data start
    cfg = load_config()
    cfg["data"]["start"], cfg["data"]["end"] = "2026-09-02", "2026-09-04"
    inv = reconstruct(cfg, trips)
    assert inv.initial.get(2, 0) == 1
    sl = inv.slots(60)
    assert (sl["inv_start"] >= 0).all()


def test_held_out_weekdays_returns_timestamps():
    from ecobicis_proyecto.run_experiment import held_out_weekdays
    slots = pd.DataFrame({"date": pd.to_datetime(["2026-10-01", "2026-10-03", "2026-10-05", "2026-09-30"])})
    cfg = {"study": {"train_end": "2026-10-01"}, "data": {"end": "2026-11-01", "holidays": []}}
    days = held_out_weekdays(slots, cfg)
    assert days == [T("2026-10-01"), T("2026-10-05")]
    assert all(isinstance(d, pd.Timestamp) for d in days)


def test_bike_first_seen_before_replay_start_is_kept():
    from ecobicis_proyecto.config import load_config
    from ecobicis_proyecto.inventory import reconstruct
    trips = trips_df([
        (1, 1, 2, "2026-08-01 08:00", "2026-08-01 08:10"),   # stray old trip, before the replay start
        (1, 2, 1, "2026-09-03 09:00", "2026-09-03 09:10"),   # rented from 2 inside the period
    ] + [(b, 3, 3, "2026-09-01 07:00", "2026-09-01 07:05") for b in range(10, 2010)])  # bulk: data start
    cfg = load_config()
    cfg["data"]["start"], cfg["data"]["end"] = "2026-09-02", "2026-09-04"
    inv = reconstruct(cfg, trips)
    assert inv.initial.get(2, 0) == 1
    assert (inv.slots(60)["inv_start"] >= 0).all()


def test_overlapping_trips_deliver_before_next_pickup():
    trips = trips_df([
        (1, 1, 2, "2026-09-01 08:00", "2026-09-01 08:30"),
        (1, 3, 1, "2026-09-01 08:20", "2026-09-01 08:40"),   # clock noise: starts before the last ends
    ])
    m = extract_moves(trips)
    assert len(m) == 1
    assert m.iloc[0].delivered_at < T("2026-09-01 08:20")
    ev = _build_events(trips, m, pd.DataFrame(columns=["station", "ts", "delta", "kind", "move_id"]))
    at3 = ev[ev["station"] == 3]["delta"].cumsum()
    assert (at3 >= 0).all()
