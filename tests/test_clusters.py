import numpy as np
import pandas as pd

from ecobicis_proyecto.clusters import zone_diagnostic
from ecobicis_proyecto.static import optimal_levels


class FakeRates:
    """Station 1 only receives bikes, station 2 only loses them; station 3 receives with nobody nearby."""
    def __init__(self, n):
        self.table = {1: (np.full(n, 3.0), np.zeros(n)), 2: (np.zeros(n), np.full(n, 3.0)),
                      3: (np.full(n, 3.0), np.zeros(n))}

    def rates(self, station, date, first_slot, n_slots):
        return self.table[station]


CFG = {"udf": {"penalty_lost_rental": 1, "penalty_lost_return": 1}, "time": {"slot_minutes": 15}}


def test_balanced_zone_is_fixable_but_one_sided_zone_is_not():
    n = 24
    fc = FakeRates(n)
    cap = pd.Series({1: 10, 2: 10, 3: 10})
    levels = optimal_levels(fc, cap, [1, 2, 3], pd.Timestamp("2026-10-05"), n, CFG)
    zones = pd.Series({1: 0, 2: 0, 3: 1})
    internal = pd.DataFrame({"rent_internal": [0.0, 0.0, 0.0], "return_internal": [0.0, 0.0, 0.0]}, index=[1, 2, 3])
    d = zone_diagnostic(fc, cap, zones, internal, levels, pd.Timestamp("2026-10-05"), n, CFG)
    # zone 0: inflow at 1 matches outflow at 2, so as one big station it loses little
    assert d.loc[0, "udf_zone"] < 0.3 * d.loc[0, "udf_stations"]
    # zone 1: one-sided, nothing to shuffle inside
    assert d.loc[1, "udf_zone"] > 0.9 * d.loc[1, "udf_stations"]
