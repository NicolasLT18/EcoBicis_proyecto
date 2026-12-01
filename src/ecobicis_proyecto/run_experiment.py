"""Reproduce the project's results.

    uv run python -m ecobicis_proyecto.run_experiment --config config.yaml [--scope buenavista|all]

Current stages (the rest of the plan plugs in here as it is built):
1. Inventory reconstruction for every station (Phase 1).
2. Censoring-corrected demand rates, trained on the training period (Phase 2).
3. Static night positioning: UDF-optimal 05:00 levels, replayed without daytime
   vehicles on held-out weekdays against the real 05:00 inventory.

Tables go to `outputs/` (git-ignored); figures go to `reporte/figs/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import rates as R  # noqa: E402
from .config import REPO_ROOT, load_config  # noqa: E402
from .data import aplicar_estilo  # noqa: E402
from .inventory import reconstruct  # noqa: E402
from .static import evaluate_static, optimal_levels  # noqa: E402

POLICY_LABELS = {
    "real": "Nivel real a las 5:00",
    "udf": "UDF con las mismas bicis",
    "mitad": "Todas a media capacidad",
    "udf_sin_limite": "UDF sin límite de bicis",
}
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"


def held_out_weekdays(slots: pd.DataFrame, cfg: dict) -> list[pd.Timestamp]:
    train_end = pd.Timestamp(cfg["study"]["train_end"])
    end = pd.Timestamp(cfg["data"]["end"])
    holidays = set(pd.to_datetime(cfg["data"].get("holidays", [])))
    days = sorted(slots["date"].unique())
    return [d for d in days if train_end <= d < end and d.day_of_week < 5 and d not in holidays]


def plot_rates(rates: pd.DataFrame, out: Path):
    wd = rates[rates["day_type"] == R.WEEKDAY]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    for ax, (st, col, title) in zip(axes, [(271, "lam", "Estación 271: devoluciones por hora"),
                                           (268, "mu", "Estación 268: rentas por hora")]):
        x = wd[wd["station"] == st].set_index("slot_of_day")
        hourly = x.groupby(x.index // 4)[[col, col + "_naive"]].sum()
        hours = (hourly.index + 5)
        ax.plot(hours, hourly[col], color=BLUE, label="Demanda estimada (corregida)")
        ax.plot(hours, hourly[col + "_naive"], color=ORANGE, label="Observada en los datos")
        ax.set(title=title, xlabel="Hora del día", ylabel="Eventos por hora", xticks=range(5, 25, 2))
        ax.set_xticklabels([f"{h % 24}" for h in range(5, 25, 2)])
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Septiembre, días hábiles: la estación vacía o llena esconde demanda", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "05_tasas_censura.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_udf_curves(levels: pd.DataFrame, real_start: pd.Series, out: Path, stations=(271, 268, 264)):
    fig, axes = plt.subplots(1, len(stations), figsize=(13, 3.8))
    for ax, st in zip(axes, stations):
        curve = levels.at[st, "udf_curve"]
        opt = int(levels.at[st, "opt_level"])
        ax.plot(np.arange(len(curve)), curve, color=BLUE)
        ax.plot([opt], [curve[opt]], "o", color=BLUE, markersize=8)
        ax.annotate(f"Óptimo: {opt} bicis", (opt, curve[opt]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)
        if st in real_start.index:
            r = real_start[st]
            ax.axvline(r, color=GRAY, linestyle="--", linewidth=1.5)
            ax.annotate(f"Real (promedio): {r:.0f}", (r, ax.get_ylim()[1]), textcoords="offset points",
                        xytext=(4, -14), fontsize=9, color="#555")
        ax.set(title=f"Estación {st} ({int(levels.at[st, 'capacity'])} puertos)",
               xlabel="Bicis a las 5:00", ylabel="Viajes perdidos esperados en el día")
    fig.suptitle("UDF de un día hábil (5:00 a 1:00), sin vehículos durante el día", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "06_udf_estaciones.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_policies(summary: pd.DataFrame, title: str, path: Path):
    s = summary.loc[[p for p in POLICY_LABELS if p in summary.index]]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s["lost_total"], color=BLUE, height=0.6)
    for yi, (p, row) in zip(y, s.iterrows()):
        ax.text(row["lost_total"], yi, f"  {row['lost_total']:,.0f}  ({row['bikes']:,.0f} bicis)",
                va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([POLICY_LABELS[p] for p in s.index])
    ax.set(xlabel="Viajes perdidos por día (promedio, sin vehículos durante el día)", title=title)
    ax.set_xlim(0, s["lost_total"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--scope", choices=["buenavista", "all"], default="all",
                    help="stations to evaluate in the replay (levels are always computed for all)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    aplicar_estilo()
    out_tables = REPO_ROOT / "outputs"
    out_figs = REPO_ROOT / "reporte" / "figs"
    out_tables.mkdir(exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    print("1/3 Reconstructing inventory ...")
    inv = reconstruct(cfg)
    slots = R.operating_calendar(inv.slots(cfg["time"]["slot_minutes"]), cfg)

    print("2/3 Estimating censoring-corrected rates ...")
    train = slots[slots["date"] < pd.Timestamp(cfg["study"]["train_end"])]
    rates = R.estimate_rates(train, cfg, cfg["study"].get("min_exposure_min", 60))
    rates.to_csv(out_tables / "tasas_entrenamiento.csv", index=False)
    plot_rates(rates, out_figs)

    print("3/3 Static night positioning ...")
    slots_per_day = 24 * 60 // cfg["time"]["slot_minutes"]
    n_slots = int(cfg["time"]["day_length_hours"] * 60 // cfg["time"]["slot_minutes"])
    forecaster = R.HistoricalRates(rates, slots_per_day)
    days = held_out_weekdays(slots, cfg)
    all_stations = sorted(set(slots["station"]) & set(inv.capacity.index))
    levels = optimal_levels(forecaster, inv.capacity, all_stations, days[0], n_slots, cfg)
    levels.drop(columns="udf_curve").to_csv(out_tables / "niveles_optimos_5am.csv")

    starts = slots[(slots["slot_of_day"] == 0) & slots["date"].isin(days)]
    real_start = starts.groupby("station")["inv_start"].mean()
    plot_udf_curves(levels, real_start, out_figs)

    scopes = {"buenavista": cfg["study"]["focus_cluster"]}
    if args.scope == "all":
        scopes["sistema"] = all_stations
    for name, stations in scopes.items():
        lv = levels.loc[[s for s in stations if s in levels.index]]
        res = evaluate_static(inv.events, slots, rates, lv, days, cfg)
        res.to_csv(out_tables / f"reposicion_nocturna_{name}.csv", index=False)
        per_day = res.groupby(["date", "policy"])[["i0", "lost_total", "lost_rentals", "lost_returns"]].sum()
        summary = per_day.groupby("policy").mean().rename(columns={"i0": "bikes"})
        print(f"\n{name}: average per held-out weekday ({len(days)} days)")
        print(summary.round(0).to_string())
        label = "Buenavista (8 estaciones)" if name == "buenavista" else "Todo el sistema"
        plot_policies(summary, f"{label}: viajes perdidos según el nivel a las 5:00",
                      out_figs / f"07_reposicion_nocturna_{name}.png")


if __name__ == "__main__":
    main()
