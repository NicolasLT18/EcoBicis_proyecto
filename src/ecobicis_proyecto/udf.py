"""User Dissatisfaction Function (UDF) engine, after Raviv & Kolka (2013).

Each station is a time-varying birth–death Markov chain on inventory states 0..C:
returns move i -> i+1 at rate λ_t, rentals move i -> i-1 at rate μ_t. Rates are
piecewise constant over rate slots (15 min by default).

    UDF(I0) = ∫_0^H [ P(empty at t | I0) · μ_t · p + P(full at t | I0) · λ_t · h ] dt

is the expected penalty from lost rentals (station empty) and lost returns
(station full) over the horizon H.

Raviv & Kolka §4 approximate the integral with the probability at the midpoint of
each step. That rule is biased near I0 = 0 (with 5-min steps it even breaks the
convexity of the UDF at I0 = 1), so here each step's integral is computed exactly:
with rates constant on a step of length δ,

    ∫_0^δ e^{R s} ds  =  upper-right block of  expm([[R, I], [0, 0]] · δ)   (Van Loan, 1978)

which gives the expected time spent in every state during the step. The result is
the exact UDF for piecewise-constant rates; the sub-step only sets the time
resolution at which truck moves can be valued.

Implementation note: instead of propagating forward from every I0, we compute the
cost-to-go vectors V_k(i) (expected penalty from step k to the horizon, starting in
state i) by a backward recursion. Then

    UDF(I0)                       = V_0[I0]
    UDF(I0, +k bikes at step s)   = cost on [0, s) + E[ V_s(shift(X_s, k)) ]

and the cost on [0, s) equals V_0[I0] − E[V_s(X_s)], so valuing a truck move is a
forward propagation to s plus two dot products.

Rates are given as **expected events per rate slot** (e.g. pickups per 15 min).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm


def generator(capacity: int, return_rate: float, rental_rate: float) -> np.ndarray:
    """Transition-rate matrix R of the birth–death chain (rates per unit time)."""
    C = capacity
    R = np.zeros((C + 1, C + 1))
    if C > 0:
        idx = np.arange(C)
        R[idx, idx + 1] = return_rate   # a return adds a bike
        R[idx + 1, idx] = rental_rate   # a rental removes a bike
    R[np.diag_indices(C + 1)] = -R.sum(axis=1)
    return R


def _step_matrices(R: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix e^{R dt} and expected time in each state, ∫_0^dt e^{R s} ds."""
    n = R.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = R
    M[:n, n:] = np.eye(n)
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def shift_distribution(dist: np.ndarray, k: int) -> np.ndarray:
    """Add k bikes (remove if k < 0) to an inventory distribution, truncating at 0 and C."""
    dist = np.asarray(dist, dtype=float)
    C = len(dist) - 1
    target = np.clip(np.arange(C + 1) + k, 0, C)
    out = np.zeros_like(dist)
    np.add.at(out, target, dist)
    return out


class StationUDF:
    """Pre-computed UDF of one station over one horizon.

    Parameters
    ----------
    capacity : number of docks C.
    returns_per_slot, rentals_per_slot : arrays (n_slots,) with λ and μ expressed as
        expected events per slot.
    slot_minutes : length of a rate slot.
    substep_minutes : time resolution for valuing moves; must divide `slot_minutes`.
    p, h : penalty per lost rental / per lost return.
    """

    def __init__(
        self,
        capacity: int,
        returns_per_slot,
        rentals_per_slot,
        slot_minutes: float = 15,
        substep_minutes: float = 5,
        p: float = 1.0,
        h: float = 1.0,
    ):
        lam = np.asarray(returns_per_slot, dtype=float)
        mu = np.asarray(rentals_per_slot, dtype=float)
        if lam.shape != mu.shape or lam.ndim != 1:
            raise ValueError("returns_per_slot and rentals_per_slot must be 1-D arrays of equal length")
        if np.any(lam < 0) or np.any(mu < 0):
            raise ValueError("rates must be non-negative")
        n_sub = slot_minutes / substep_minutes
        if abs(n_sub - round(n_sub)) > 1e-9:
            raise ValueError("substep_minutes must divide slot_minutes")
        n_sub = int(round(n_sub))

        self.capacity = int(capacity)
        self.p, self.h = float(p), float(h)
        self.slot_minutes = float(slot_minutes)
        self.dt = float(substep_minutes)
        self.n_steps = len(lam) * n_sub

        # per-minute rates on the sub-step grid
        self.lam_step = np.repeat(lam / slot_minutes, n_sub)
        self.mu_step = np.repeat(mu / slot_minutes, n_sub)

        C, dt = self.capacity, self.dt
        cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._P = []          # one-step transition matrices
        costs = []            # expected penalty accrued during each step, per start state
        for lam_t, mu_t in zip(self.lam_step, self.mu_step):
            key = (lam_t, mu_t)
            if key not in cache:
                P_full, occupancy = _step_matrices(generator(C, lam_t, mu_t), dt)
                c = occupancy[:, 0] * mu_t * self.p + occupancy[:, C] * lam_t * self.h
                cache[key] = (P_full, c)
            P_full, c = cache[key]
            self._P.append(P_full)
            costs.append(c)
        self._step_cost = costs

        # backward recursion: V[k] = c_k + P_k V[k+1]
        V = np.zeros((self.n_steps + 1, C + 1))
        for k in range(self.n_steps - 1, -1, -1):
            V[k] = costs[k] + self._P[k] @ V[k + 1]
        self.V = V

    # ------------------------------------------------------------------ basics
    @property
    def values(self) -> np.ndarray:
        """UDF(I0) for every I0 = 0..C."""
        return self.V[0]

    def value(self, i0: int) -> float:
        return float(self.V[0, i0])

    def optimal_inventory(self) -> int:
        """Initial inventory that minimises the UDF (lowest one if tied)."""
        return int(np.argmin(self.V[0]))

    def step_at(self, minutes: float) -> int:
        """Grid step index for a time offset (minutes from the horizon start), clipped to the horizon."""
        return int(np.clip(round(minutes / self.dt), 0, self.n_steps))

    def distribution(self, i0, step: int) -> np.ndarray:
        """Inventory distribution at `step` given the initial state (int) or distribution (array)."""
        if np.ndim(i0) == 0:
            d = np.zeros(self.capacity + 1)
            d[int(i0)] = 1.0
        else:
            d = np.asarray(i0, dtype=float)
        for k in range(step):
            d = d @ self._P[k]
        return d

    def forward(self, i0: int, start_step: int, n: int) -> np.ndarray:
        """Distributions at steps start_step .. start_step + n given state i0 at start_step.

        Steps past the horizon keep the last distribution. Shape (n + 1, C + 1).
        """
        out = np.empty((n + 1, self.capacity + 1))
        d = np.zeros(self.capacity + 1)
        d[int(i0)] = 1.0
        out[0] = d
        for j in range(n):
            s = start_step + j
            if s < self.n_steps:
                d = d @ self._P[s]
            out[j + 1] = d
        return out

    def gains_at(self, dist: np.ndarray, step: int, ks: np.ndarray) -> np.ndarray:
        """Expected penalty saved by adding ks bikes (negative: removing) at `step`,
        when the inventory distribution at that step is `dist`. Vectorised over ks."""
        step = min(step, self.n_steps)
        V = self.V[step]
        idx = np.arange(self.capacity + 1)
        shifted = V[np.clip(idx[None, :] + np.asarray(ks)[:, None], 0, self.capacity)]
        return dist @ V - shifted @ dist

    # --------------------------------------------------------------- injection
    def value_with_injection(self, i0, step: int, k: int) -> float:
        """UDF when k bikes are added (k < 0: removed) at grid `step`.

        `i0` may be an integer state or a distribution over 0..C.
        """
        v0 = float(self.distribution(i0, 0) @ self.V[0])
        d = self.distribution(i0, step)
        cost_before = v0 - float(d @ self.V[step])
        return cost_before + float(shift_distribution(d, k) @ self.V[step])

    def injection_gain(self, i0, step: int, k: int) -> float:
        """Reduction in expected penalty from adding k bikes at `step` (positive = better)."""
        d = self.distribution(i0, step)
        return float(d @ self.V[step] - shift_distribution(d, k) @ self.V[step])

    # ------------------------------------------------------------------ bounds
    def bounds(self, refine: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Raviv & Kolka's lower / upper approximations of the UDF (eq. 4–5), per I0.

        They use the min / max of the empty and full probabilities at the two ends of
        each step. That only brackets the true value when those probabilities are
        monotone within the step; they need not be (e.g. starting one bike below a
        small capacity, P(full) can rise above its end-of-step value and fall back).
        So these are bounds only in the limit of small steps: `refine` splits every
        sub-step into that many pieces. Since `values` is already exact, this is a
        diagnostic for the paper's method, not a guarantee.
        """
        C = self.capacity
        h_dt = self.dt / refine
        Pi = np.eye(C + 1)
        lb = np.zeros(C + 1)
        ub = np.zeros(C + 1)
        cache: dict[tuple[float, float], np.ndarray] = {}
        for k in range(self.n_steps):
            mu_t, lam_t = self.mu_step[k], self.lam_step[k]
            if (lam_t, mu_t) not in cache:
                cache[(lam_t, mu_t)] = expm(generator(C, lam_t, mu_t) * h_dt)
            P_small = cache[(lam_t, mu_t)]
            for _ in range(refine):
                Pn = Pi @ P_small
                e0, e1 = Pi[:, 0], Pn[:, 0]
                f0, f1 = Pi[:, C], Pn[:, C]
                lb += h_dt * (np.minimum(e0, e1) * mu_t * self.p + np.minimum(f0, f1) * lam_t * self.h)
                ub += h_dt * (np.maximum(e0, e1) * mu_t * self.p + np.maximum(f0, f1) * lam_t * self.h)
                Pi = Pn
        return lb, ub


def monte_carlo_udf(
    capacity: int,
    returns_per_slot,
    rentals_per_slot,
    i0: int,
    slot_minutes: float = 15,
    p: float = 1.0,
    h: float = 1.0,
    n_runs: int = 10_000,
    injection: tuple[float, int] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Simulate the station directly and return (mean penalty, standard error).

    Lost rentals happen when a renter arrives at an empty station; lost returns when a
    returner arrives at a full one. `injection=(minute, k)` adds k bikes at that time.
    Used to validate `StationUDF`.
    """
    rng = rng or np.random.default_rng(0)
    lam = np.asarray(returns_per_slot, dtype=float) / slot_minutes
    mu = np.asarray(rentals_per_slot, dtype=float) / slot_minutes
    C = capacity
    totals = np.empty(n_runs)
    for r in range(n_runs):
        inv = i0
        penalty = 0.0
        injected = injection is None
        for s in range(len(lam)):
            t0, t1 = s * slot_minutes, (s + 1) * slot_minutes
            rate = lam[s] + mu[s]
            t = t0
            while True:
                dt = rng.exponential(1 / rate) if rate > 0 else np.inf
                t_next = t + dt
                if not injected and injection[0] < min(t_next, t1):
                    # memorylessness: restart the clock at the injection time
                    inv = int(np.clip(inv + injection[1], 0, C))
                    injected = True
                    t = injection[0]
                    continue
                if t_next >= t1:
                    break
                t = t_next
                if rng.random() < lam[s] / rate:   # a returner arrives
                    if inv == C:
                        penalty += h
                    else:
                        inv += 1
                else:                              # a renter arrives
                    if inv == 0:
                        penalty += p
                    else:
                        inv -= 1
        totals[r] = penalty
    return float(totals.mean()), float(totals.std(ddof=1) / np.sqrt(n_runs))
