"""Reproduce the project's results.

    uv run python -m ecobicis_proyecto.run_experiment --config config.yaml [--scope buenavista|all]

Stages:
1. Inventory reconstruction for every station (Phase 1).
2. Censoring-corrected demand rates, trained on the training period (Phase 2).
3. Static night positioning: UDF-optimal 05:00 levels, replayed without daytime
   vehicles on held-out weekdays against the real 05:00 inventory.
4. Dispatch: replay held-out weekdays with vehicles under each policy, fleet size
   and reserve size (Phases 3–5).

`--stage static` runs 1–3 only (~5 min); `--stage dispatch` runs 1, 2 and 4.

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
from . import experiments as E  # noqa: E402
from .inventory import load_trips, reconstruct  # noqa: E402
from .clusters import assign_zones, internal_share, zone_diagnostic  # noqa: E402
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
    days = sorted(pd.Timestamp(d) for d in slots["date"].unique())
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
                    help="stations to evaluate in the static replay (levels are always computed for all)")
    ap.add_argument("--stage", choices=["static", "dispatch", "robustness", "zones", "spread", "zonal", "all"], default="all")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    aplicar_estilo()
    out_tables = REPO_ROOT / "outputs"
    out_figs = REPO_ROOT / "reporte" / "figs"
    out_tables.mkdir(exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    print("1/4 Reconstructing inventory ...")
    trips = load_trips(cfg)
    inv = reconstruct(cfg, trips)
    slots = R.operating_calendar(inv.slots(cfg["time"]["slot_minutes"]), cfg)

    print("2/4 Estimating censoring-corrected rates ...")
    train = slots[slots["date"] < pd.Timestamp(cfg["study"]["train_end"])]
    rates = R.estimate_rates(train, cfg, cfg["study"].get("min_exposure_min", 60))
    rates.to_csv(out_tables / "tasas_entrenamiento.csv", index=False)
    plot_rates(rates, out_figs)

    days = held_out_weekdays(slots, cfg)
    if args.stage in ("static", "all"):
        run_static(cfg, args, inv, slots, rates, days, out_tables, out_figs)
    if args.stage in ("zones", "all"):
        run_zones(cfg, inv, slots, rates, trips, days, out_tables, out_figs)
    if args.stage in ("dispatch", "robustness", "all"):
        run_dispatch(cfg, inv, slots, rates, trips, days, out_tables, out_figs,
                     base=args.stage in ("dispatch", "all"), robustness=args.stage in ("robustness", "all"))
    if args.stage in ("zonal", "all"):
        run_zonal(cfg, inv, slots, rates, trips, days, out_tables, out_figs)
    if args.stage in ("spread", "all"):
        run_spread(cfg, inv, slots, rates, trips, days, out_tables, out_figs)


def run_static(cfg, args, inv, slots, rates, days, out_tables, out_figs):
    print("3/4 Static night positioning ...")
    slots_per_day = 24 * 60 // cfg["time"]["slot_minutes"]
    n_slots = int(cfg["time"]["day_length_hours"] * 60 // cfg["time"]["slot_minutes"])
    forecaster = R.HistoricalRates(rates, slots_per_day)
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


def run_dispatch(cfg, inv, slots, rates, trips, days, out_tables, out_figs, base=True, robustness=True):
    n_days = cfg["experiments"]["test_days"]
    days = days[:n_days]
    print(f"4/4 Dispatch experiments on {len(days)} held-out weekdays ...")
    shared = E.prepare(cfg, inv, slots, rates, trips, days)
    current = E.current_operation_losses(slots, rates, days, cfg)
    current.to_csv(out_tables / "operacion_actual_estimada.csv")
    print("Current operation (estimated from data), per day:")
    print(current.mean().round(0).to_string())
    base_file = out_tables / "despacho_resultados.csv"
    if base:
        res = E.run_grid(shared, days, cfg["experiments"].get("workers", 4))
        res.to_csv(base_file, index=False)
        keys = ["policy", "fleet", "reserve", "night"]
        summary = res.groupby(keys)[["lost_total", "lost_rentals", "lost_returns", "lost_focus", "bikes_moved",
                                     "vehicle_km", "min_empty", "min_full", "bikes_start"]].mean()
        summary.round(1).to_csv(out_tables / "despacho_resumen.csv")
        print(summary.round(0).to_string())
        plot_fleet_curves(res, cfg, out_figs / "08_despacho_vehiculos.png")
        plot_reserve(res, cfg, out_figs / "09_reserva_buenavista.png")
    if robustness:
        rob = E.run_grid(shared, days, cfg["experiments"].get("workers", 4), E.robustness_scenarios(cfg))
        rob.to_csv(out_tables / "despacho_robustez.csv", index=False)
        summ = rob.groupby(["escenario", "policy", "fleet", "reserve"])[
            ["lost_total", "lost_focus", "bikes_moved", "legs_min", "legs"]].mean()
        summ["leg_avg_min"] = summ["legs_min"] / summ["legs"].clip(lower=1)
        summ.round(1).to_csv(out_tables / "despacho_robustez_resumen.csv")
        print(summ.round(1).to_string())
        sim_real = None
        if base_file.exists():
            b = pd.read_csv(base_file)
            if (b["policy"] == "operacion_real").any():
                sim_real = float(b.loc[b["policy"] == "operacion_real", "lost_total"].mean())
        plot_robustness(rob, current, cfg, out_figs / "10_escenarios_operacion.png", sim_real)


def run_zonal(cfg, inv, slots, rates, trips, days, out_tables, out_figs):
    days = days[: cfg["experiments"]["test_days"]]
    print(f"Zonal dispatch on {len(days)} held-out weekdays ...")
    shared = E.prepare(cfg, inv, slots, rates, trips, days)
    res = E.run_grid(shared, days, cfg["experiments"].get("workers", 4), E.zonal_scenarios(cfg))
    res.to_csv(out_tables / "despacho_zonas.csv", index=False)
    res["escenario"] = res.get("escenario", pd.Series(index=res.index, dtype=object)).fillna("base")
    res["zonas"] = res["zonas"].fillna("")
    summ = res.groupby(["escenario", "fleet", "zonas"])[["lost_total", "lost_focus", "bikes_moved",
                                                           "vehicle_km"]].mean()
    summ.round(1).to_csv(out_tables / "despacho_zonas_resumen.csv")
    print(summ.round(0).to_string())
    base_file = out_tables / "despacho_resultados.csv"
    if base_file.exists():
        plot_zonal(res, pd.read_csv(base_file), cfg, out_figs / "13_despacho_por_zonas.png")


def plot_zonal(res: pd.DataFrame, base: pd.DataFrame, cfg: dict, path: Path):
    free = base[(base["policy"] == "udf") & (base["reserve"] == 0) & (base["night"] == "real")]
    free = free.groupby("fleet")["lost_total"].mean()
    thr = base[(base["policy"] == "umbral") & (base["night"] == "real")].groupby("fleet")["lost_total"].mean()
    z = res[(res["escenario"] == "base") & (res["zonas"] != "candidatos")].groupby(["zonas", "fleet"])["lost_total"].mean()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thr.index, thr.values, color=GRAY, marker="o", label="Regla de umbral")
    ax.plot(free.index, free.values, color=BLUE, marker="o", label="UDF libre")
    styles = {"fijas": ("#9ec5f0", "s", "UDF por zonas (fijas)"),
              "prestamo": ("#eb6834", "^", "UDF por zonas + préstamo"),
              "bloques": ("#7a3a9e", "D", "UDF por zonas, reparto por bloques + préstamo")}
    for k, (c, m, lab) in styles.items():
        if k in z.index.get_level_values(0):
            ax.plot(z.loc[k].index, z.loc[k].values, color=c, marker=m, label=lab)
    ctrl = res[(res["escenario"] == "base") & (res["zonas"] == "candidatos")].groupby("fleet")["lost_total"].mean()
    if len(ctrl):
        ax.plot(ctrl.index, ctrl.values, linestyle="none", marker="*", markersize=14, color="#1baf7a",
                label="UDF libre con alarmas por zona (sin zona fija por vehículo)")
    ops = base[base["policy"] == "operacion_real"]
    if len(ops):
        ax.axhline(ops["lost_total"].mean(), color="#222", linestyle=":", linewidth=1.8,
                   label="Operación real de Ecobici (sus movimientos, en el simulador)")
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Vehículos de balanceo", ylabel="Viajes perdidos por día (promedio)",
           title="¿Conviene asignar los vehículos por zona?")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_zones(cfg, inv, slots, rates, trips, days, out_tables, out_figs):
    print("Zone diagnostic ...")
    zc = cfg["zones"]
    coords = E.load_station_coords(cfg["data"]["gbfs_file"])
    stations = sorted(set(slots["station"]) & set(inv.capacity.index) & set(coords.index))
    zones = assign_zones(coords, stations, zc["n_zones"])
    fc = R.HistoricalRates(rates, 24 * 60 // cfg["time"]["slot_minutes"])
    n_slots = int(cfg["time"]["day_length_hours"] * 60 // cfg["time"]["slot_minutes"])
    levels = optimal_levels(fc, inv.capacity, stations, days[0], n_slots, cfg)
    train_end = pd.Timestamp(cfg["study"]["train_end"])
    train_days = [pd.Timestamp(d) for d in slots["date"].unique() if pd.Timestamp(d) < train_end]
    internal = internal_share(trips, zones, train_days)
    diag = zone_diagnostic(fc, inv.capacity, zones, internal, levels, days[0], n_slots, cfg, top=zc["top"])
    names = coords["name"]
    diag["estacion_principal"] = [max(m, key=lambda s: inv.capacity.get(s, 0)) for m in diag["members"]]
    diag["nombre"] = diag["estacion_principal"].map(names)
    diag.drop(columns="members").to_csv(out_tables / "diagnostico_zonas.csv")
    print(diag.drop(columns="members").head(zc["top"]).round(0).to_string())

    d = diag.dropna(subset=["udf_zone"]).sort_values("udf_stations")
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))
    fixable = (d["udf_stations"] - d["udf_zone"]).clip(lower=0)
    ax.barh(y, d["udf_zone"], color=ORANGE, height=0.6, label="No se arregla dentro de la zona")
    ax.barh(y, fixable, left=d["udf_zone"] + d["udf_stations"].max() * 0.004, color=BLUE, height=0.6,
            label="Se arregla moviendo bicis dentro de la zona")
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(r["udf_stations"], yi, f"  {r['share_unfixable']:.0%}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.nombre[:38]} ({int(r.stations)} est.)" for r in d.itertuples()], fontsize=8)
    ax.set(xlabel="Viajes perdidos por día con el mejor nivel a las 5:00 (sin vehículos)",
           title="Zonas con más viajes perdidos: ¿se arreglan moviendo bicis dentro de la zona?")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_figs / "11_diagnostico_zonas.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


SPREAD_POLICIES = ("sin_vehiculos", "umbral", "udf", "udf_zonas")


def run_spread(cfg, inv, slots, rates, trips, days, out_tables, out_figs):
    """Do vehicles pile up in one part of the city during the day?"""
    zc = cfg["zones"]
    days = days[: zc.get("spread_days", 3)]
    print(f"Vehicle spread over the day ({len(days)} days) ...")
    sh = E.prepare(cfg, inv, slots, rates, trips, days)
    net = sh["net"]
    demand_w = np.zeros(net.n)
    for dd in sh["day_data"].values():
        np.add.at(demand_w, dd["demand"].origin, 1)
    labels, names = sh["macro"]
    nz = len(names)
    fleet = cfg["fleet"]["vehicles"]
    track, lost = [], []
    for day in days:
        for pol in SPREAD_POLICIES:
            sc = {"policy": pol.replace("_zonas", ""), "fleet": 0 if pol == "sin_vehiculos" else fleet,
                  "reserve": 0, "night": "real", "zonas": "bloques" if pol == "udf_zonas" else ""}
            sim = E.make_sim(day, sc, sh)
            sim.run()
            lz = np.bincount(labels, weights=sim.lost_rentals + sim.lost_returns, minlength=nz)
            lost += [{"policy": pol, "date": day, "zone": z, "lost": lz[z]} for z in range(nz)]
            for t, pos in sim.v_track:
                cnt = np.bincount(labels[pos], minlength=nz)
                track += [{"policy": pol, "date": day, "hour": 5 + int(t // 60), "zone": z, "vehicles": cnt[z]}
                          for z in range(nz)]
            print(f"   {day:%Y-%m-%d} {pol} done", flush=True)
    track, lost = pd.DataFrame(track), pd.DataFrame(lost)
    hourly = track.groupby(["policy", "zone", "hour"])["vehicles"].mean().unstack("hour")
    lost_z = lost.groupby(["policy", "zone"])["lost"].mean().unstack("policy")
    summ = pd.DataFrame({
        "zona": names,
        "estaciones": np.bincount(labels, minlength=nz),
        "demanda_pct": 100 * np.bincount(labels, weights=demand_w, minlength=nz) / demand_w.sum(),
        "perdidos_sin_vehiculos_pct": 100 * lost_z["sin_vehiculos"] / lost_z["sin_vehiculos"].sum(),
    })
    for pol in SPREAD_POLICIES[1:]:
        h = hourly.loc[pol]
        summ[f"vehiculos_prom_{pol}"] = h.mean(axis=1)
        summ[f"vehiculos_min_{pol}"] = h.min(axis=1)
        summ[f"vehiculos_max_{pol}"] = h.max(axis=1)
        summ[f"perdidos_{pol}"] = lost_z[pol]
    summ["perdidos_sin_vehiculos"] = lost_z["sin_vehiculos"]
    summ = summ.sort_values("demanda_pct", ascending=False)
    summ.round(1).to_csv(out_tables / "vehiculos_por_zona.csv", index=False)
    print(summ.round(1).to_string(index=False))

    order = list(summ.index)
    panels = SPREAD_POLICIES[1:]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 0.5 * nz + 2), sharey=True)
    vmax = max(hourly.loc[p].to_numpy().max() for p in panels)
    titles = {"umbral": "Regla de umbral", "udf": "UDF libre", "udf_zonas": "UDF por zonas (bloques)"}
    for ax, pol in zip(axes, panels):
        title = titles[pol]
        h = hourly.loc[pol].loc[order]
        im = ax.imshow(h.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.iloc[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 * vmax else "black")
        ax.set_xticks(range(h.shape[1]))
        ax.set_xticklabels([f"{c % 24}" for c in h.columns], fontsize=8)
        ax.set(xlabel="Hora", title=f"{title} ({fleet} vehículos)")
        ax.grid(False)
    axes[0].set_yticks(range(nz))
    axes[0].set_yticklabels([f"{summ.loc[z, 'zona']}  ({summ.loc[z, 'demanda_pct']:.0f}% de la demanda)"
                             for z in order], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Vehículos en la zona (promedio)")
    fig.suptitle("¿Dónde están los vehículos a lo largo del día?", fontsize=13)
    fig.savefig(out_figs / "12_vehiculos_por_zona.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(rob: pd.DataFrame, current: pd.DataFrame, cfg: dict, path: Path,
                    sim_real: float | None = None):
    labels = {"umbral": "Regla de umbral", "udf": "Despacho UDF"}
    stock = cfg["reserve"]["stock"]
    ops = list(cfg["operating_scenarios"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    width = 0.27
    x = np.arange(len(ops))
    for i, (pol, res_, color, lab) in enumerate([("umbral", 0, ORANGE, labels["umbral"]),
                                                  ("udf", 0, BLUE, labels["udf"]),
                                                  ("udf", stock, "#1baf7a", f"UDF + reserva ({stock})")]):
        sub = rob[(rob["policy"] == pol) & (rob["reserve"] == res_) & rob["escenario"].isin(ops)]
        m = sub.groupby("escenario")["lost_total"].mean().reindex(ops)
        ax.bar(x + (i - 1) * width, m, width=width * 0.92, color=color, label=lab)
    if sim_real is not None:
        ax.axhline(sim_real, color="#222", linestyle=":", linewidth=1.8,
                   label="Operación real (sus movimientos, en el simulador)")
    ax.axhline(current["lost_total"].mean(), color=GRAY, linestyle="--", linewidth=1.5,
               label="Operación real (estimada directo de los datos)")
    names = {k: f"{k.capitalize()}\n{int(round(cfg['fleet']['vehicles'] * v['vehicle_share']))} veh. × {v['vehicle_capacity']} bicis"
             for k, v in cfg["operating_scenarios"].items()}
    ax.set_xticks(x)
    ax.set_xticklabels([names[o] for o in ops])
    ax.set(ylabel="Viajes perdidos por día", title="Escenarios de operación")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    ax = axes[1]
    traf = rob[rob["escenario"].str.startswith("trafico_x")]
    for pol, color in [("umbral", ORANGE), ("udf", BLUE)]:
        sub = traf[traf["policy"] == pol]
        g = sub.groupby("travel")
        m = g["lost_total"].mean()
        leg = (g["legs_min"].sum() / g["legs"].sum().clip(lower=1))
        ax.plot(leg.to_numpy(), m.to_numpy(), marker="o", color=color, label=labels[pol])
    ax.set(xlabel="Duración promedio de un trayecto de vehículo (min)", ylabel="Viajes perdidos por día",
           title=f"Efecto del tráfico ({cfg['fleet']['vehicles']} vehículos)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _mean_ci(df, col):
    g = df.groupby("fleet")[col]
    m, s, n = g.mean(), g.std(ddof=1), g.count()
    return m, 1.96 * s / np.sqrt(n)


def plot_fleet_curves(res: pd.DataFrame, cfg: dict, path: Path):
    real = res[res["night"] == "real"]
    none = real[real["policy"] == "sin_vehiculos"]["lost_total"].mean()
    stock = cfg["reserve"]["stock"]
    series = [("Regla de umbral (20 % / 80 %)", ORANGE, (real["policy"] == "umbral")),
              ("Despacho UDF", BLUE, (real["policy"] == "udf") & (real["reserve"] == 0)),
              (f"Despacho UDF + reserva en Buenavista ({stock} bicis)", "#1baf7a",
               (real["policy"] == "udf") & (real["reserve"] == stock))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, col, title, ref in [
            (axes[0], "lost_total", "Todo el sistema", none),
            (axes[1], "lost_focus", "Buenavista (8 estaciones)",
             real[real["policy"] == "sin_vehiculos"]["lost_focus"].mean())]:
        for label, color, mask in series:
            m, ci = _mean_ci(real[mask], col)
            x = np.r_[0, m.index.to_numpy()]
            y = np.r_[ref, m.to_numpy()]
            ax.plot(x, y, color=color, marker="o", markersize=5, label=label)
            ax.fill_between(m.index, m - ci, m + ci, color=color, alpha=0.12, linewidth=0)
        ops = real[real["policy"] == "operacion_real"]
        if len(ops):
            ax.axhline(ops[col].mean(), color="#222", linestyle=":", linewidth=1.8,
                       label="Operación real de Ecobici (sus movimientos, en el simulador)")
        ax.axvline(cfg["fleet"]["vehicles"], color=GRAY, linestyle="--", linewidth=1)
        ax.annotate(f"Escenario base ({cfg['fleet']['vehicles']})", (cfg["fleet"]["vehicles"], ax.get_ylim()[1]),
                    textcoords="offset points", xytext=(4, -14), fontsize=9, color="#555")
        ax.set(title=title, xlabel="Número de vehículos de balanceo (20 bicis c/u)",
               ylabel="Viajes perdidos por día")
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    n_days = res["date"].nunique()
    fig.suptitle(f"Viajes perdidos según la flota ({n_days} días hábiles de octubre; banda: IC 95 %)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_reserve(res: pd.DataFrame, cfg: dict, path: Path):
    base = cfg["fleet"]["vehicles"]
    r = res[(res["policy"] == "udf") & (res["fleet"] == base) & (res["night"] == "real")]
    m = r.groupby("reserve")[["lost_total", "lost_focus"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, col, title in [(axes[0], "lost_total", "Todo el sistema"), (axes[1], "lost_focus", "Buenavista")]:
        x = np.arange(len(m))
        ax.bar(x, m[col], color=BLUE, width=0.6)
        for xi, v in zip(x, m[col]):
            ax.text(xi, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(s)}" for s in m.index])
        ax.set(title=title, xlabel="Bicis en la reserva a las 5:00", ylabel="Viajes perdidos por día")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Despacho UDF con {base} vehículos: efecto de una reserva junto a Buenavista", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
