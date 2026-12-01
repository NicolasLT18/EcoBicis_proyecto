import numpy as np
import pytest

from ecobicis_proyecto.udf import StationUDF, generator, monte_carlo_udf, shift_distribution

# A commuter-like station: rentals dominate in the morning, returns in the evening.
MORNING_EVENING_RETURNS = [1, 1, 2, 2, 1, 1, 3, 5, 6, 6, 5, 3]
MORNING_EVENING_RENTALS = [5, 6, 6, 4, 2, 1, 1, 1, 2, 2, 1, 1]


def make(capacity=12, lam=MORNING_EVENING_RETURNS, mu=MORNING_EVENING_RENTALS, **kw):
    return StationUDF(capacity, lam, mu, **kw)


def test_generator_rows_sum_to_zero():
    R = generator(5, 0.3, 0.7)
    assert np.allclose(R.sum(axis=1), 0)
    assert R[0, 1] == 0.3 and R[1, 0] == 0.7 and R[0, 0] == -0.3 and R[5, 5] == -0.7


def test_shift_distribution_truncates():
    d = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.allclose(shift_distribution(d, 2), [0, 0, 0.1, 0.9])
    assert np.allclose(shift_distribution(d, -1), [0.3, 0.3, 0.4, 0])
    assert np.allclose(shift_distribution(d, 0), d)


@pytest.mark.parametrize("p,h", [(1, 1), (1, 2), (2, 0.5)])
def test_udf_is_convex_in_initial_inventory(p, h):
    v = make(capacity=20, p=p, h=h).values
    second_diff = v[2:] - 2 * v[1:-1] + v[:-2]
    assert np.all(second_diff >= -1e-10)


def test_udf_lies_between_raviv_kolka_bounds():
    u = make()
    lb, ub = u.bounds()
    assert np.all(lb <= u.values + 1e-10)
    assert np.all(u.values <= ub + 1e-10)


@pytest.mark.parametrize("i0", [0, 4, 12])
def test_matrix_method_agrees_with_monte_carlo(i0):
    u = make(substep_minutes=1)
    mean, se = monte_carlo_udf(12, MORNING_EVENING_RETURNS, MORNING_EVENING_RENTALS, i0,
                               n_runs=6000, rng=np.random.default_rng(i0))
    assert abs(u.value(i0) - mean) < 4 * se + 0.02


def test_injection_agrees_with_monte_carlo():
    u = make(substep_minutes=1)
    minute, k = 90, -5
    expected = u.value_with_injection(10, u.step_at(minute), k)
    mean, se = monte_carlo_udf(12, MORNING_EVENING_RETURNS, MORNING_EVENING_RENTALS, 10,
                               n_runs=6000, injection=(minute, k), rng=np.random.default_rng(7))
    assert abs(expected - mean) < 4 * se + 0.02


def test_zero_rates_give_zero_udf():
    u = StationUDF(10, np.zeros(8), np.zeros(8))
    assert np.allclose(u.values, 0)
    assert u.value_with_injection(3, 4, 2) == pytest.approx(0)


def test_capacity_one_matches_closed_form():
    # Two-state chain with constant rates: P(empty at t | full at 0) = μ/(λ+μ) (1 − e^{−(λ+μ)t}).
    lam_min, mu_min, T = 0.2, 0.3, 60.0
    n_slots = int(T / 15)
    u = StationUDF(1, [lam_min * 15] * n_slots, [mu_min * 15] * n_slots, substep_minutes=1)
    a = lam_min + mu_min
    integral_empty = mu_min / a * (T - (1 - np.exp(-a * T)) / a)       # ∫ P(empty | start full)
    integral_full = T - integral_empty
    expected = integral_empty * mu_min + integral_full * lam_min
    assert u.value(1) == pytest.approx(expected, rel=1e-9)


def test_injection_consistency():
    u = make()
    # k = 0 changes nothing
    assert u.value_with_injection(5, 10, 0) == pytest.approx(u.value(5))
    # injecting at time 0 is the same as starting with more bikes (truncated at C)
    assert u.value_with_injection(5, 0, 3) == pytest.approx(u.value(8))
    assert u.value_with_injection(5, 0, 30) == pytest.approx(u.value(12))
    # gain is the difference
    s = u.step_at(60)
    assert u.injection_gain(5, s, -2) == pytest.approx(u.value(5) - u.value_with_injection(5, s, -2))


def test_morning_station_wants_bikes():
    # Mostly rentals in the morning → optimal starting stock is high.
    u = make()
    assert u.optimal_inventory() >= 6


def test_substep_must_divide_slot():
    with pytest.raises(ValueError):
        StationUDF(5, [1, 1], [1, 1], slot_minutes=15, substep_minutes=4)


def test_udf_does_not_depend_on_substep():
    # The per-step integral is exact, so the sub-step only sets time resolution.
    assert np.allclose(make(substep_minutes=15).values, make(substep_minutes=1).values)


def test_endpoint_bounds_need_small_steps():
    # Probabilities are not monotone within a coarse 15-min step here, so the paper's
    # endpoint upper bound falls below the exact UDF; refining the grid restores it.
    u = StationUDF(5, [33.4], [43.3], substep_minutes=15)
    _, ub_coarse = u.bounds()
    assert (ub_coarse < u.values - 1e-6).any()
    lb, ub = u.bounds(refine=30)
    assert np.all(lb <= u.values + 1e-9) and np.all(u.values <= ub + 1e-9)


def test_forward_and_gains_match_injection_gain():
    u = make()
    d = u.forward(6, 0, 12)
    assert np.allclose(d[12], u.distribution(6, 12))
    gains = u.gains_at(d[12], 12, np.array([-3, 0, 4]))
    assert gains[1] == pytest.approx(0)
    assert gains[0] == pytest.approx(u.injection_gain(6, 12, -3))
    assert gains[2] == pytest.approx(u.injection_gain(6, 12, 4))
