"""Demand rates per station and 15-min slot, corrected for censoring (Phase 2).

Rentals can only be observed while a station has bikes, and returns only while it
has free docks. Averaging observed counts would therefore underestimate demand
exactly where it matters (Buenavista sits empty most of the midday). Instead:

    μ_s(t) = Σ_days pickups(s, t) / Σ_days minutes with bikes(s, t)      × slot length
    λ_s(t) = Σ_days returns(s, t) / Σ_days minutes with free docks(s, t) × slot length

pooled over days of the same type (weekday / weekend). This is the maximum-likelihood
estimate of a Poisson rate observed over the uncensored exposure. When a slot was
almost never uncensored (exposure below `min_exposure_min`), the observed mean is
used instead and the slot is flagged, since there is no information about true demand.

`RateForecaster` is the interface the dispatch policies use. `HistoricalRates` is
the default; the team's 2–3 h predictor can implement the same interface later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

WEEKDAY, WEEKEND = "weekday", "weekend"


def operating_calendar(slots: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add operating date (day starts at `day_start_hour`), slot-of-day index and day type."""
    t = cfg["time"]
    day_start = pd.Timedelta(hours=t["day_start_hour"])
    slot_len = pd.Timedelta(minutes=t["slot_minutes"])
    s = slots.copy()
    shifted = s["slot"] - day_start
    s["date"] = shifted.dt.normalize()
    s["slot_of_day"] = ((shifted - s["date"]) // slot_len).astype(int)
    s["day_type"] = np.where(s["date"].dt.day_of_week >= 5, WEEKEND, WEEKDAY)
    return s


def usable_station_days(slots: pd.DataFrame, cfg: dict) -> pd.Series:
    """Boolean per row: drop holidays and station-days that look closed (few events)."""
    d = cfg["data"]
    holidays = pd.to_datetime(d.get("holidays", []))
    events = slots.groupby(["station", "date"])[["pickups", "returns"]].transform("sum").sum(axis=1)
    open_day = events > d.get("closed_station_day_max_events", 2)
    return open_day & ~slots["date"].isin(holidays)


def estimate_rates(slots: pd.DataFrame, cfg: dict, min_exposure_min: float = 60.0) -> pd.DataFrame:
    """Censoring-corrected μ (rentals) and λ (returns) per station, day type and slot of day.

    `slots` must come from `operating_calendar`. Returns columns: mu, lam (expected
    events per slot), mu_naive, lam_naive (plain means), exposure minutes, n_days and
    flags for slots whose correction had too little exposure.
    """
    slot_min = cfg["time"]["slot_minutes"]
    s = slots[usable_station_days(slots, cfg)].copy()
    s["avail_rent"] = (slot_min - s["min_empty"]).clip(lower=0)
    s["avail_return"] = (slot_min - s["min_full"]).clip(lower=0)
    g = s.groupby(["station", "day_type", "slot_of_day"])
    agg = g.agg(pickups=("pickups", "sum"), returns=("returns", "sum"),
                exp_rent=("avail_rent", "sum"), exp_return=("avail_return", "sum"),
                n_days=("date", "nunique"))
    agg["mu_naive"] = agg["pickups"] / agg["n_days"]
    agg["lam_naive"] = agg["returns"] / agg["n_days"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = agg["pickups"] / agg["exp_rent"] * slot_min
        lam = agg["returns"] / agg["exp_return"] * slot_min
    agg["mu_low_exposure"] = agg["exp_rent"] < min_exposure_min
    agg["lam_low_exposure"] = agg["exp_return"] < min_exposure_min
    agg["mu"] = np.where(agg["mu_low_exposure"], agg["mu_naive"], mu)
    agg["lam"] = np.where(agg["lam_low_exposure"], agg["lam_naive"], lam)
    return agg.reset_index()


class RateForecaster(ABC):
    """Expected returns (λ) and rentals (μ) per slot for a station over a horizon."""

    @abstractmethod
    def rates(self, station: int, date: pd.Timestamp, first_slot: int, n_slots: int
              ) -> tuple[np.ndarray, np.ndarray]:
        """Return (returns_per_slot, rentals_per_slot), each of length n_slots."""


class HistoricalRates(RateForecaster):
    """Censoring-corrected historical averages by day type (default forecaster)."""

    def __init__(self, rates: pd.DataFrame, slots_per_day: int):
        self.slots_per_day = slots_per_day
        self._table: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for (station, day_type), g in rates.groupby(["station", "day_type"]):
            lam = np.zeros(slots_per_day)
            mu = np.zeros(slots_per_day)
            idx = g["slot_of_day"].to_numpy()
            keep = idx < slots_per_day
            lam[idx[keep]] = g["lam"].to_numpy()[keep]
            mu[idx[keep]] = g["mu"].to_numpy()[keep]
            self._table[(int(station), day_type)] = (lam, mu)

    def rates(self, station, date, first_slot, n_slots):
        day_type = WEEKEND if pd.Timestamp(date).day_of_week >= 5 else WEEKDAY
        lam, mu = self._table.get((int(station), day_type),
                                  (np.zeros(self.slots_per_day), np.zeros(self.slots_per_day)))
        end = min(first_slot + n_slots, self.slots_per_day)
        out_l, out_m = np.zeros(n_slots), np.zeros(n_slots)
        out_l[: end - first_slot] = lam[first_slot:end]
        out_m[: end - first_slot] = mu[first_slot:end]
        return out_l, out_m
