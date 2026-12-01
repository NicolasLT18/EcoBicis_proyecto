import numpy as np
import pytest

from ecobicis_proyecto.policies import NoVehicles, ThresholdPolicy, UDFDispatch
from ecobicis_proyecto.sim import DayDemand, Job, Network, SimConfig, Simulator
from ecobicis_proyecto.udf import StationUDF


def line_network(caps=(2, 2, 2)):
    n = len(caps)
    return Network(ids=np.arange(1, n + 1), capacity=np.array(caps), lat=np.full(n, 19.4),
                   lon=-99.15 + 0.01 * np.arange(n), is_depot=np.zeros(n, dtype=bool))


def demand(rows):
    rows = np.array(rows, dtype=float).reshape(-1, 4)
    return DayDemand(rent_t=rows[:, 0], origin=rows[:, 1].astype(int), dest=rows[:, 2].astype(int),
                     duration=rows[:, 3], latent=np.zeros(len(rows), dtype=bool))


CFG = SimConfig(vehicles=1, vehicle_capacity=20, travel_overhead_min=5, speed_kmh_peak=10,
                speed_kmh_offpeak=10, horizon_min=300, decision_interval_min=30)


def test_lost_rental_and_diverted_return():
    net = line_network((2, 1, 2))
    # t=1: rent at 0 → 1 (station 1 already full → diverted to nearest with a dock)
    # t=2: rent at 2 (empty) → lost
    dem = demand([[1, 0, 1, 10], [2, 2, 0, 5]])
    sim = Simulator(net, dem, initial=np.array([1, 1, 0]), policy=NoVehicles(), cfg=CFG)
    m = sim.run()
    assert m["lost_rentals"] == 1 and m["lost_returns"] == 1
    assert sim.inv.sum() == 2                      # bikes are conserved
    assert sim.inv[1] == 1 and sim.inv[0] + sim.inv[2] == 1


def test_vehicle_job_moves_bikes_and_clears_pending():
    net = line_network((10, 10, 10))

    class OneJob:
        done = False

        def decide(self, sim, vehicles):
            if self.done:
                return {}
            self.done = True
            return {0: Job(pickup=0, k=6, drop=2)}

    sim = Simulator(net, demand([]), initial=np.array([8, 0, 1]), policy=OneJob(), cfg=CFG,
                    vehicle_start=np.array([1]))
    m = sim.run()
    assert sim.inv.tolist() == [2, 0, 7]
    assert m["bikes_moved"] == 6 and m["vehicle_km"] > 0
    assert np.all(sim.pending == 0) and sim.v_load[0] == 0


def test_vehicle_loads_only_what_is_there():
    net = line_network((10, 10, 3))

    class OneJob:
        done = False

        def decide(self, sim, vehicles):
            if self.done:
                return {}
            self.done = True
            return {0: Job(pickup=0, k=6, drop=2)}

    sim = Simulator(net, demand([]), initial=np.array([4, 0, 1]), policy=OneJob(), cfg=CFG)
    sim.run()
    # 4 loaded, only 2 docks free at the drop: 2 stay on board
    assert sim.inv.tolist() == [0, 0, 3] and sim.v_load[0] == 2
    assert np.all(sim.pending == 0)


def test_threshold_policy_moves_from_full_to_empty():
    net = line_network((10, 10, 10))
    sim = Simulator(net, demand([]), initial=np.array([10, 5, 0]), policy=ThresholdPolicy(), cfg=CFG)
    sim.run()
    assert sim.inv.tolist() == [5, 5, 5]


def test_udf_dispatch_relieves_station_that_will_overflow():
    net = line_network((10, 10, 10))
    n_slots = 20
    quiet = np.zeros(n_slots)
    busy_returns = np.full(n_slots, 4.0)            # station 0 keeps receiving bikes
    busy_rentals = np.full(n_slots, 4.0)            # station 2 keeps losing bikes
    udfs = [StationUDF(10, busy_returns, quiet, substep_minutes=5),
            StationUDF(10, quiet, quiet, substep_minutes=5),
            StationUDF(10, quiet, busy_rentals, substep_minutes=5)]
    policy = UDFDispatch(udfs, alarm_threshold=0.3, min_value=0.1)
    sim = Simulator(net, demand([]), initial=np.array([9, 5, 1]), policy=policy, cfg=CFG,
                    vehicle_start=np.array([1]))
    jobs = policy.decide(sim, [0])
    assert jobs[0].pickup == 0 and jobs[0].drop == 2 and jobs[0].k > 0
    assert jobs[0].value > 0


def test_allocate_vehicles_minimum_and_proportional():
    from ecobicis_proyecto.policies import allocate_vehicles
    q = allocate_vehicles(np.array([100.0, 0.0, 300.0]), 10, minimum=2)
    assert q.sum() == 10 and q.min() >= 2
    assert q.tolist() == [3, 2, 5]                  # 4 extra split 1:0:3
    with pytest.raises(ValueError):
        allocate_vehicles(np.ones(6), 10, minimum=2)


def test_reassign_moves_only_surplus_vehicles():
    from ecobicis_proyecto.policies import reassign
    net = line_network((10, 10, 10, 10))
    zone_of = np.array([0, 0, 1, 1])
    vz = np.array([0, 0, 0, 1])
    pos = np.array([0, 1, 1, 3])
    new = reassign(vz, np.array([2, 2]), pos, zone_of, net.dist_km)
    assert np.bincount(new).tolist() == [2, 2]
    assert new[3] == 1 and new.tolist().count(0) == 2
    assert new[0] == 0                              # the vehicle at station 1 (closest to zone 1) moved


def test_zonal_dispatch_keeps_jobs_touching_home_zone():
    from ecobicis_proyecto.policies import ZonePlan
    net = line_network((10, 10, 10))
    n_slots = 20
    quiet = np.zeros(n_slots)
    udfs = [StationUDF(10, np.full(n_slots, 4.0), quiet, substep_minutes=5),
            StationUDF(10, quiet, quiet, substep_minutes=5),
            StationUDF(10, quiet, np.full(n_slots, 4.0), substep_minutes=5)]
    # vehicle 0 belongs to zone 1 (station 1 only): the 0 → 2 job does not touch it
    plan = ZonePlan(np.array([0, 1, 2]), 3, 1, minimum=0, lend=False)
    plan.vehicle_zone = np.array([1])
    policy = UDFDispatch(udfs, alarm_threshold=0.3, min_value=0.1, zones=plan)
    sim = Simulator(net, demand([]), initial=np.array([9, 5, 1]), policy=policy, cfg=CFG,
                    vehicle_start=np.array([1]))
    assert policy.decide(sim, [0]) == {}
    # with lending, the idle vehicle helps the neighbouring zones
    plan.lend = True
    policy._cand_block = None
    jobs = policy.decide(sim, [0])
    assert jobs[0].pickup == 0 and jobs[0].drop == 2
    # home zone 2: the same job now touches it
    plan.lend, plan.vehicle_zone = False, np.array([2])
    policy._cand_block = None
    jobs = policy.decide(sim, [0])
    assert jobs[0].drop == 2


def test_zonal_blocks_reallocate_during_run():
    from ecobicis_proyecto.policies import ZonePlan
    net = line_network((10, 10, 10, 10))
    n_slots = 20
    quiet = np.zeros(n_slots)
    busy = np.r_[np.zeros(8), np.full(12, 4.0)]     # zones 1's stations get busy after 2 h
    udfs = [StationUDF(10, quiet, quiet, substep_minutes=5), StationUDF(10, quiet, quiet, substep_minutes=5),
            StationUDF(10, busy, quiet, substep_minutes=5), StationUDF(10, quiet, busy, substep_minutes=5)]
    plan = ZonePlan(np.array([0, 0, 1, 1]), 2, 4, minimum=1, lend=True, block_hours=[7], day_start_hour=5)
    plan.initial(udfs, np.array([5, 5, 5, 5]))
    policy = UDFDispatch(udfs, alarm_threshold=0.3, min_value=0.1, zones=plan)
    sim = Simulator(net, demand([]), initial=np.array([5, 5, 5, 5]), policy=policy,
                    cfg=SimConfig(**{**CFG.__dict__, "vehicles": 4}), vehicle_start=np.array([0, 1, 2, 3]))
    sim.run()
    assert len(plan.history) == 2
    assert plan.history[1][1].tolist() == [1, 3]   # after 07:00 zone 1 needs the vehicles


def test_vehicle_at_full_station_does_not_loop_forever():
    net = line_network((2, 10, 10))

    class DropHere:
        calls = 0

        def decide(self, sim, vehicles):
            self.calls += 1
            assert self.calls < 1000
            return {v: Job(drop=0) for v in vehicles if sim.v_load[v] > 0}

    sim = Simulator(net, demand([]), initial=np.array([2, 0, 0]), policy=DropHere(), cfg=CFG,
                    vehicle_start=np.array([0]))
    sim.v_load[0] = 3                               # leftover bikes, station 0 is full
    sim.run()
    assert sim.v_load[0] == 3


def test_udf_dispatch_values_each_load_at_its_own_arrival_time():
    net = line_network((40, 10, 40))
    n_slots = 20
    quiet = np.zeros(n_slots)
    udfs = [StationUDF(40, np.full(n_slots, 6.0), quiet, substep_minutes=5),
            StationUDF(10, quiet, quiet, substep_minutes=5),
            StationUDF(40, quiet, np.full(n_slots, 6.0), substep_minutes=5)]
    policy = UDFDispatch(udfs, alarm_threshold=0.3, min_value=0.1)
    seen = []
    orig = policy._gain

    def spy(s, state, step_now, offset_min, ks):
        seen.append((s, round(offset_min, 3), tuple(np.atleast_1d(ks))))
        return orig(s, state, step_now, offset_min, ks)

    policy._gain = spy
    sim = Simulator(net, demand([]), initial=np.array([38, 5, 2]), policy=policy, cfg=CFG,
                    vehicle_start=np.array([1]))
    policy.decide(sim, [0])
    offsets_at_A = {ks: off for s, off, ks in seen if s == 0 and len(ks) == 1}
    assert len(set(offsets_at_A.values())) > 1      # different k → different arrival time


def test_external_moves_are_replayed():
    import pandas as pd
    net = line_network((10, 10, 10))
    moves = pd.DataFrame({"t_remove": [10.0, 20.0], "from_node": [0, 1], "t_deliver": [40.0, 50.0],
                          "to_node": [2, 2]})
    sim = Simulator(net, demand([]), initial=np.array([1, 0, 0]), policy=NoVehicles(), cfg=CFG,
                    external_moves=moves)
    m = sim.run()
    assert sim.inv.tolist() == [0, 0, 1]           # the second move finds station 1 empty
    assert m["bikes_moved"] == 1
