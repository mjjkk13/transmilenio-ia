"""
Generador de los conjuntos de datos SINTÉTICOS de las Actividades 3 y 4.

Por qué sintéticos
------------------
Las fuentes abiertas reales (TransMilenio S.A. en Datos Abiertos Bogotá) publican
entradas y salidas del sistema troncal por estación y franja horaria, pero:
  * no traen una etiqueta de "nivel de congestión" (la Act. 3 la necesita),
  * no traen variables de contexto como lluvia o eventos en la misma tabla,
  * su formato y cobertura cambian de un mes a otro.
Por eso se construye una MUESTRA SIMULADA que imita su estructura (estación,
fecha, franja horaria, entradas, salidas) sobre las 67 estaciones de la red de la
Actividad 2. Los valores NO son datos oficiales; los patrones (picos de 6-7 a. m.
y 5-6 p. m., más demanda en días hábiles, efecto de la lluvia) se fijaron a mano
para que se parezcan a lo que describen las fuentes oficiales.

Archivos que produce (en la misma carpeta):
  estaciones_atributos.csv          67 filas  (una por estación)
  observaciones_congestion.csv      estación x día x hora  -> Actividad 3
  perfiles_demanda_estaciones.csv   67 filas, perfil horario -> Actividad 4

Uso:  python datos/generar_datos.py        (semilla fija = 2026, reproducible)
"""

import math
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from sistema.base_conocimiento import ESTACIONES, TRONCALES  # noqa: E402

SEMILLA = 2026
CARPETA = os.path.dirname(os.path.abspath(__file__))
HORAS = list(range(5, 23))                    # 5:00 a 22:00 (18 franjas de 1 h)
FECHA_INICIO = date(2026, 3, 2)               # lunes
N_DIAS = 28                                   # 4 semanas completas
FESTIVOS = {date(2026, 3, 23)}                # San José (trasladado al lunes)

# Uso del suelo dominante alrededor de la estación (asignación aproximada,
# hecha a criterio para el ejercicio; no es una capa oficial).
USO_SUELO = {
    "residencial": [
        "Portal Norte", "Toberín", "Calle 146", "Alcalá", "Portal Usme", "Portal Tunal",
        "Molinos", "Santa Lucía", "Calle 40 Sur", "Quiroga", "Olaya", "Portal Américas",
        "Patio Bonito", "Banderas", "Marsella", "Portal Sur", "Venecia", "Alquería",
        "NQS Calle 38A Sur", "Portal Suba", "21 Ángeles", "Suba Av. Boyacá",
        "Portal 80", "Av. Cali", "Minuto de Dios", "Portal Eldorado", "Normandía",
        "Niza Calle 127",
    ],
    "empresarial": [
        "Calle 100", "Calle 85", "Calle 76", "Calle 72", "Calle 26", "Calle 19",
        "Av. Jiménez", "Museo del Oro", "El Tiempo", "CAN", "Gobernación", "CAD",
        "Centro Memoria", "Suba Calle 100", "Calle 127",
    ],
    "universitario": [
        "U. Nacional", "Universidades", "Las Aguas", "Calle 45", "Calle 57",
        "Av. 68", "Campín",
    ],
    "comercial": [
        "Héroes", "Restrepo", "Ricaurte", "Puente Aranda", "De La Sabana", "Paloquemao",
        "Tercer Milenio",
        "Hospital", "Comuneros", "Santa Isabel", "Av. El Dorado", "Simón Bolívar",
        "Av. Chile", "NQS Calle 75", "Rionegro", "San Martín", "Polo",
    ],
}

# Perfil horario relativo (5:00 ... 22:00) de ENTRADAS y SALIDAS por uso del suelo.
#                    5    6    7    8    9   10   11   12   13   14   15   16   17   18   19   20   21   22
PERFIL_ENTRADAS = {
    "residencial":   [6.0, 10., 9.0, 5.5, 3.0, 2.2, 2.0, 2.2, 2.3, 2.2, 2.4, 2.8, 3.2, 3.0, 2.4, 1.6, 1.0, 0.5],
    "empresarial":   [0.6, 1.2, 2.0, 2.2, 2.0, 2.0, 2.4, 3.4, 3.2, 2.6, 3.2, 4.5, 8.5, 9.5, 6.0, 3.0, 1.6, 0.8],
    "universitario": [0.5, 1.5, 2.5, 2.8, 3.0, 3.4, 4.0, 5.5, 5.5, 4.2, 4.0, 4.6, 5.8, 6.2, 5.2, 4.2, 3.0, 1.2],
    "comercial":     [1.2, 2.5, 3.5, 3.6, 3.4, 3.6, 4.0, 4.6, 4.6, 4.2, 4.2, 4.8, 5.8, 5.6, 4.0, 2.6, 1.6, 0.8],
}
PERFIL_SALIDAS = {
    "residencial":   [0.4, 0.8, 1.2, 1.4, 1.6, 1.8, 2.0, 2.6, 2.6, 2.4, 2.6, 3.4, 5.5, 8.5, 9.0, 6.5, 4.0, 2.0],
    "empresarial":   [2.0, 6.5, 9.5, 8.5, 5.0, 3.2, 3.0, 3.4, 3.2, 2.8, 2.6, 2.6, 2.6, 2.2, 1.4, 0.8, 0.5, 0.3],
    "universitario": [1.5, 5.0, 8.0, 6.5, 4.8, 4.2, 4.0, 4.6, 4.4, 3.8, 3.4, 3.2, 3.4, 3.0, 2.2, 1.4, 0.8, 0.4],
    "comercial":     [1.0, 3.0, 4.8, 5.0, 4.6, 4.4, 4.4, 4.6, 4.4, 4.0, 3.8, 3.8, 4.0, 3.6, 2.6, 1.6, 1.0, 0.5],
}

# Estaciones cercanas a escenarios de eventos (estadio El Campín, Movistar Arena,
# parque Simón Bolívar): un sábado por la noche tienen un pico adicional.
ESTACIONES_EVENTO = ["Campín", "Simón Bolívar", "U. Nacional", "NQS Calle 75", "Av. Chile"]
DIAS_EVENTO = {date(2026, 3, 7), date(2026, 3, 21)}   # sábados con concierto/partido
HORAS_EVENTO = {17, 18, 19, 20, 21, 22}


def _troncales_por_estacion():
    sirve = {}
    for troncal, seq in TRONCALES.items():
        letra = troncal.split(" ")[0]
        for e in seq:
            sirve.setdefault(e, set()).add(letra)
    return sirve


def _zona(lat, lon):
    """Zona aproximada de la ciudad a partir de las coordenadas."""
    if lat >= 4.66:
        return "norte"
    if lat <= 4.595:
        return "sur"
    if lon <= -74.105:
        return "occidente"
    return "centro"


def construir_estaciones(rng):
    uso_de = {e: uso for uso, lista in USO_SUELO.items() for e in lista}
    faltan = set(ESTACIONES) - set(uso_de)
    if faltan:
        raise ValueError(f"Estaciones sin uso del suelo asignado: {sorted(faltan)}")
    sirve = _troncales_por_estacion()
    filas = []
    for nombre, (lat, lon) in ESTACIONES.items():
        n_tr = len(sirve[nombre])
        es_portal = nombre.startswith("Portal")
        tipo = "portal" if es_portal else ("intercambio" if n_tr > 1 else "sencilla")
        # capacidad de atención (pasajeros/hora que la estación mueve con comodidad)
        capacidad = {"portal": 9000, "intercambio": 6500, "sencilla": 3500}[tipo]
        capacidad = int(round(capacidad * rng.uniform(0.85, 1.15), -1))
        filas.append({
            "estacion": nombre,
            "troncal_principal": sorted(sirve[nombre])[0],
            "n_troncales": n_tr,
            "tipo_estacion": tipo,
            "es_portal": int(es_portal),
            "zona": _zona(lat, lon),
            "uso_suelo": uso_de[nombre],
            "latitud": lat,
            "longitud": lon,
            "capacidad_pax_hora": capacidad,
        })
    return pd.DataFrame(filas)


def _volumen_base(fila, rng):
    """Entradas diarias típicas de un día hábil (escala aproximada)."""
    base = {"portal": 60000, "intercambio": 30000, "sencilla": 13000}[fila["tipo_estacion"]]
    return base * rng.lognormal(0.0, 0.25)


def _factor_dia(d):
    if d in FESTIVOS or d.weekday() == 6:
        return 0.40, "festivo_domingo"
    if d.weekday() == 5:
        return 0.62, "sabado"
    return 1.00, "habil"


def generar(semilla=SEMILLA, guardar=True):
    rng = np.random.default_rng(semilla)
    est = construir_estaciones(rng)
    est["volumen_base_dia"] = [_volumen_base(f, rng) for _, f in est.iterrows()]

    # Lluvia por día y hora: más probable en la tarde (régimen bimodal de marzo)
    dias = [FECHA_INICIO + timedelta(days=i) for i in range(N_DIAS)]
    lluvia = {}
    for d in dias:
        dia_lluvioso = rng.random() < 0.55
        for h in HORAS:
            p = 0.04 + (0.30 if (dia_lluvioso and 13 <= h <= 19) else 0.0)
            lluvia[(d, h)] = int(rng.random() < p)

    # Ninguna estación es "pura": su perfil mezcla el uso dominante (55 %-90 %)
    # con los demás usos del suelo del entorno, en proporciones aleatorias.
    usos = list(PERFIL_ENTRADAS)
    norm = {u: (np.array(PERFIL_ENTRADAS[u]) / sum(PERFIL_ENTRADAS[u]),
                np.array(PERFIL_SALIDAS[u]) / sum(PERFIL_SALIDAS[u])) for u in usos}

    filas = []
    for _, e in est.iterrows():
        w_dom = rng.uniform(0.55, 0.90)
        w_otros = rng.dirichlet(np.ones(len(usos) - 1)) * (1 - w_dom)
        pesos = dict(zip([u for u in usos if u != e["uso_suelo"]], w_otros))
        pesos[e["uso_suelo"]] = w_dom
        pe = sum(pesos[u] * norm[u][0] for u in usos)
        ps = sum(pesos[u] * norm[u][1] for u in usos)
        for d in dias:
            f_dia, tipo_dia = _factor_dia(d)
            # fines de semana: perfil más plano (menos pico laboral)
            if tipo_dia != "habil":
                plano = np.ones(len(HORAS)) / len(HORAS)
                pe_d, ps_d = 0.5 * pe + 0.5 * plano, 0.5 * ps + 0.5 * plano
            else:
                pe_d, ps_d = pe, ps
            for i, h in enumerate(HORAS):
                ll = lluvia[(d, h)]
                ev = int(d in DIAS_EVENTO and e["estacion"] in ESTACIONES_EVENTO and h in HORAS_EVENTO)
                f_ll = 1.12 if ll else 1.0              # con lluvia más gente usa el sistema y se represa
                f_ev = 2.6 if ev else 1.0
                ruido_e, ruido_s = rng.lognormal(0, 0.12, size=2)
                v = e["volumen_base_dia"] * f_dia
                entradas = int(round(v * pe_d[i] * f_ll * f_ev * ruido_e))
                salidas = int(round(v * ps_d[i] * f_ll * f_ev * ruido_s))
                # ocupación de la estación: personas que la atraviesan / capacidad
                ocupacion = (entradas + salidas) / e["capacidad_pax_hora"]
                ocupacion *= 1.15 if ll else 1.0        # la lluvia además ralentiza la operación
                if ocupacion < 0.55:
                    nivel = "bajo"
                elif ocupacion < 0.90:
                    nivel = "medio"
                else:
                    nivel = "alto"
                filas.append({
                    "fecha": d.isoformat(),
                    "dia_semana": d.weekday(),
                    "tipo_dia": tipo_dia,
                    "hora": h,
                    "estacion": e["estacion"],
                    "lluvia": ll,
                    "evento": ev,
                    "entradas": entradas,
                    "salidas": salidas,
                    "ocupacion": round(ocupacion, 3),
                    "nivel_congestion": nivel,
                })
    obs = pd.DataFrame(filas)

    # Perfiles de la Actividad 4: promedio de días hábiles por estación y hora,
    # en formato ancho (una fila por estación).
    habiles = obs[obs["tipo_dia"] == "habil"]
    ent = habiles.pivot_table(index="estacion", columns="hora", values="entradas", aggfunc="mean")
    sal = habiles.pivot_table(index="estacion", columns="hora", values="salidas", aggfunc="mean")
    ent.columns = [f"ent_h{h:02d}" for h in ent.columns]
    sal.columns = [f"sal_h{h:02d}" for h in sal.columns]
    perf = pd.concat([ent, sal], axis=1).round(1)
    perf.insert(0, "salidas_dia", sal.sum(axis=1).round(0))
    perf.insert(0, "entradas_dia", ent.sum(axis=1).round(0))
    perf = perf.reset_index()
    orden = list(est["estacion"])
    perf["__o"] = perf["estacion"].map(orden.index)
    perf = perf.sort_values("__o").drop(columns="__o").reset_index(drop=True)

    est_out = est.drop(columns="volumen_base_dia")
    if guardar:
        est_out.to_csv(os.path.join(CARPETA, "estaciones_atributos.csv"), index=False, encoding="utf-8")
        obs.to_csv(os.path.join(CARPETA, "observaciones_congestion.csv"), index=False, encoding="utf-8")
        perf.to_csv(os.path.join(CARPETA, "perfiles_demanda_estaciones.csv"), index=False, encoding="utf-8")
    return est_out, obs, perf


if __name__ == "__main__":
    est, obs, perf = generar()
    print(f"estaciones_atributos.csv          {len(est):>6} filas x {est.shape[1]} columnas")
    print(f"observaciones_congestion.csv      {len(obs):>6} filas x {obs.shape[1]} columnas")
    print(f"perfiles_demanda_estaciones.csv   {len(perf):>6} filas x {perf.shape[1]} columnas")
    print("\nDistribución de nivel_congestion:")
    print(obs["nivel_congestion"].value_counts().to_string())
