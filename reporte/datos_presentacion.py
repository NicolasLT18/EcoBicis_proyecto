"""Small tidy tables behind the presentation charts (reporte/graficas_presentacion.ipynb).

Reads the pipeline outputs in `outputs/` (run `run_experiment` first) plus the
reconstruction for the hour-by-hour view, and writes `reporte/datos_presentacion/*.csv`.

    uv run python reporte/datos_presentacion.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ecobicis_proyecto import rates as R
from ecobicis_proyecto.config import REPO_ROOT, load_config
from ecobicis_proyecto.inventory import load_trips, reconstruct
from ecobicis_proyecto.run_experiment import held_out_weekdays
from ecobicis_proyecto.udf import StationUDF

OUT = REPO_ROOT / "outputs"
DEST = REPO_ROOT / "reporte" / "datos_presentacion"
FOCUS_STATION = 271                    # censoring example


def mean_ci(df: pd.DataFrame, by: list[str], col: str = "lost_total") -> pd.DataFrame:
    g = df.groupby(by)[col]
    out = g.agg(["mean", "std", "count"]).reset_index()
    half = 1.96 * out["std"] / np.sqrt(out["count"])
    return out.assign(low=out["mean"] - half, high=out["mean"] + half).drop(columns=["std", "count"])


def main():
    cfg = load_config(str(REPO_ROOT / "config.yaml"))
    DEST.mkdir(parents=True, exist_ok=True)
    stock = cfg["reserve"]["stock"]
    t = cfg["time"]

    base = pd.read_csv(OUT / "despacho_resultados.csv")
    zon = pd.read_csv(OUT / "despacho_zonas.csv")
    zon["zonas"] = zon["zonas"].fillna("")
    zon["escenario"] = zon["escenario"].fillna("base")
    rob = pd.read_csv(OUT / "despacho_robustez.csv")
    cur = pd.read_csv(OUT / "operacion_actual_estimada.csv")
    real = base[base["night"] == "real"]

    def pick(df, **kw):
        m = np.ones(len(df), dtype=bool)
        for k, v in kw.items():
            m &= df[k].to_numpy() == v
        return df[m]

    fleet = cfg["fleet"]["vehicles"]
    rows = [
        ("Sin vehículos (simulación)", pick(real, policy="sin_vehiculos")),
        ("Regla de umbral", pick(real, policy="umbral", fleet=fleet)),
        ("UDF inicial", pick(real, policy="udf", fleet=fleet, reserve=0)),
        ("UDF, vehículos por zona", pick(zon[zon["escenario"] == "base"], fleet=fleet, zonas="fijas")),
        ("UDF, alarmas por zona", pick(zon[zon["escenario"] == "base"], fleet=fleet, zonas="candidatos")),
    ]
    pol = pd.DataFrame([{"politica": n, "sistema": d["lost_total"].mean(), "buenavista": d["lost_focus"].mean()}
                        for n, d in rows])
    pol.to_csv(DEST / "politicas_49.csv", index=False)
    ops = pick(real, policy="operacion_real")
    pd.DataFrame([
        {"estimacion": "Directo de los datos", "sistema": cur["lost_total"].mean(), "buenavista": cur["lost_focus"].mean()},
        {"estimacion": "Sus movimientos en el simulador", "sistema": ops["lost_total"].mean(),
         "buenavista": ops["lost_focus"].mean()},
    ]).to_csv(DEST / "operacion_actual.csv", index=False)

    none = pick(real, policy="sin_vehiculos")["lost_total"].mean()
    curves = [mean_ci(pick(real, policy="umbral"), ["fleet"]).assign(politica="Regla de umbral"),
              mean_ci(pick(real, policy="udf", reserve=0), ["fleet"]).assign(politica="UDF inicial"),
              mean_ci(pick(zon[zon["escenario"] == "base"], zonas="fijas"), ["fleet"]).assign(politica="UDF por zonas")]
    fl = pd.concat(curves, ignore_index=True).rename(columns={"fleet": "vehiculos", "mean": "perdidos"})
    fl = pd.concat([fl, pd.DataFrame([{"vehiculos": 0, "perdidos": none, "low": none, "high": none,
                                       "politica": p} for p in fl["politica"].unique()])], ignore_index=True)
    fl.sort_values(["politica", "vehiculos"]).to_csv(DEST / "flota.csv", index=False)

    ops_rob = rob[rob["escenario"].isin(cfg["operating_scenarios"]) & (rob["reserve"] == 0)]
    esc = ops_rob.groupby(["escenario", "policy"])["lost_total"].mean().reset_index()
    zc = zon[(zon["escenario"] == "conservador") & (zon["zonas"] == "bloques")]
    extra = [{"escenario": "base", "policy": "udf_zonas",
              "lost_total": pick(zon[zon["escenario"] == "base"], fleet=fleet, zonas="fijas")["lost_total"].mean()},
             {"escenario": "conservador", "policy": "udf_zonas", "lost_total": zc["lost_total"].mean()}]
    esc = pd.concat([esc, pd.DataFrame(extra)], ignore_index=True)
    names = {k: f"{k.capitalize()}\n{int(round(fleet * v['vehicle_share']))} veh. × {v['vehicle_capacity']} bicis"
             for k, v in cfg["operating_scenarios"].items()}
    esc["etiqueta"] = esc["escenario"].map(names)
    esc.to_csv(DEST / "escenarios.csv", index=False)

    traf = rob[rob["escenario"].str.startswith("trafico_x")].copy()
    traf["factor"] = traf["escenario"].str.replace("trafico_x", "").astype(float)
    tr = traf.groupby(["factor", "policy"]).agg(perdidos=("lost_total", "mean"), legs_min=("legs_min", "sum"),
                                               legs=("legs", "sum")).reset_index()
    tr["trayecto_min"] = tr["legs_min"] / tr["legs"]
    tr.drop(columns=["legs_min", "legs"]).to_csv(DEST / "trafico.csv", index=False)

    res = pick(real, policy="udf", fleet=fleet).groupby("reserve")[["lost_total", "lost_focus"]].mean()
    res.reset_index().rename(columns={"reserve": "bicis", "lost_total": "sistema", "lost_focus": "buenavista"}) \
        .to_csv(DEST / "reserva.csv", index=False)

    vz = pd.read_csv(OUT / "vehiculos_por_zona.csv")
    vz[["zona", "demanda_pct", "perdidos_sin_vehiculos_pct", "vehiculos_prom_udf", "vehiculos_prom_udf_zonas"]] \
        .to_csv(DEST / "vehiculos_por_zona.csv", index=False)

    dz = pd.read_csv(OUT / "diagnostico_zonas.csv").dropna(subset=["udf_zone"])
    dz["es_buenavista"] = dz["estacion_principal"].isin(cfg["study"]["focus_cluster"])
    dz[["nombre", "stations", "udf_stations", "udf_zone", "share_unfixable", "es_buenavista"]] \
        .sort_values("udf_zone", ascending=False).to_csv(DEST / "diagnostico_zonas.csv", index=False)

    night = pd.read_csv(OUT / "reposicion_nocturna_sistema.csv")
    nd = night.groupby(["date", "policy"])[["i0", "lost_total"]].sum().groupby("policy").mean()
    nd.reset_index().rename(columns={"i0": "bicis"}).to_csv(DEST / "noche.csv", index=False)

    # rates of the focus station: corrected vs observed, per hour (weekday)
    rt = pd.read_csv(OUT / "tasas_entrenamiento.csv")
    s = rt[(rt["station"] == FOCUS_STATION) & (rt["day_type"] == "weekday")].copy()
    s["hora"] = (t["day_start_hour"] + s["slot_of_day"] * t["slot_minutes"] / 60).astype(int) % 24
    s.groupby("hora", sort=False)[["lam", "lam_naive", "mu", "mu_naive"]].sum().reset_index() \
        .to_csv(DEST / "censura_271.csv", index=False)

    # reconstruction: share of station-time empty / full by hour, and the focus station's UDF
    trips = load_trips(cfg)
    inv = reconstruct(cfg, trips)
    slots = R.operating_calendar(inv.slots(t["slot_minutes"]), cfg)
    days = held_out_weekdays(slots, cfg)[: cfg["experiments"]["test_days"]]   # same days as the dispatch runs
    sd = slots[slots["date"].isin(days)].copy()
    sd["hora"] = (t["day_start_hour"] + sd["slot_of_day"] * t["slot_minutes"] / 60).astype(int) % 24
    train = slots[slots["date"] < pd.Timestamp(cfg["study"]["train_end"])]
    rates = R.estimate_rates(train, cfg, cfg["study"].get("min_exposure_min", 60))
    # current operation, lost trips by hour (same estimate as experiments.current_operation_losses)
    n_slots = int(t["day_length_hours"] * 60 // t["slot_minutes"])
    op = sd[sd["slot_of_day"] < n_slots].merge(rates[["station", "day_type", "slot_of_day", "mu", "lam"]],
                                               on=["station", "day_type", "slot_of_day"], how="left")
    op = op.fillna({"mu": 0, "lam": 0})
    op["rentas_perdidas"] = op["mu"] * op["min_empty"] / t["slot_minutes"]
    op["devoluciones_perdidas"] = op["lam"] * op["min_full"] / t["slot_minutes"]
    (op.groupby("hora", sort=False)[["rentas_perdidas", "devoluciones_perdidas"]].sum() / len(days)) \
        .reset_index().to_csv(DEST / "perdidos_por_hora.csv", index=False)
    fc = R.HistoricalRates(rates, 24 * 60 // t["slot_minutes"])
    curves = []
    for st in cfg["study"]["focus_cluster"]:
        lam, mu = fc.rates(st, days[0], 0, n_slots)
        C = int(inv.capacity.loc[st])
        u = StationUDF(C, lam, mu, slot_minutes=t["slot_minutes"], substep_minutes=5,
                       p=cfg["udf"]["penalty_lost_rental"], h=cfg["udf"]["penalty_lost_return"])
        start = sd[(sd["station"] == st) & (sd["slot_of_day"] == 0)]["inv_start"].mean()
        curves.append(pd.DataFrame({"estacion": st, "bicis_5am": np.arange(C + 1), "perdidos": u.values,
                                    "real_promedio": start}))
    pd.concat(curves, ignore_index=True).to_csv(DEST / "udf_buenavista.csv", index=False)
    print("written:", sorted(p.name for p in DEST.glob("*.csv")))


if __name__ == "__main__":
    main()
