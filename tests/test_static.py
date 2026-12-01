import numpy as np
import pandas as pd

from ecobicis_proyecto.static import allocate_budget, replay_station_day


def test_replay_counts_lost_trips():
    times = np.array([1, 2, 3, 4, 5])
    rent = np.array([True, True, False, False, False])
    assert replay_station_day(1, 2, times, rent) == (1, 1)     # 2nd rental lost, 3rd return lost
    assert replay_station_day(2, 2, times, rent) == (0, 1)


def test_budget_allocation_follows_largest_savings():
    levels = pd.DataFrame({"udf_curve": [np.array([10.0, 4.0, 1.0, 0.5]),     # savings 6, 3, 0.5
                                         np.array([5.0, 0.0, 0.0, 2.0])]},    # savings 5, 0, -2
                          index=[1, 2])
    assert allocate_budget(levels, 2).to_dict() == {1: 1, 2: 1}
    assert allocate_budget(levels, 3).to_dict() == {1: 2, 2: 1}
    assert allocate_budget(levels, 10).to_dict() == {1: 3, 2: 1}   # never place harmful bikes
