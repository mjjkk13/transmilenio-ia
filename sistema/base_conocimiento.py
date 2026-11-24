"""
Base de conocimiento del sistema TransMilenio (Bogotá) — RED SIMPLIFICADA.

Advertencia académica:
  * Se modela un subconjunto de estaciones reales de cada troncal (no todas).
  * Las coordenadas son APROXIMADAS (precisión de unos cientos de metros) y los
    tiempos se ESTIMAN a partir de ellas; no son datos oficiales de TransMilenio S.A.
  * Un cambio de troncal se modela como transbordo, aunque en la operación real
    algunas rutas recorren varias troncales sin cambiar de bus.
  Para datos oficiales: capa "Estaciones Troncales de TRANSMILENIO" en
  https://datosabiertos.bogota.gov.co (licencia CC BY 4.0).

La base tiene dos partes:
  1. HECHOS: estacion/3, tramo/5, enlace_peatonal/4, portal/1, parametro/2
  2. REGLAS lógicas (cláusulas de Horn) que el motor usa para deducir
     conexion/4, sirve/2, transferencia/3, transitable/4 y demora/2.
"""

import math

from .motor_inferencia import BaseConocimiento, Regla

# ---------------------------------------------------------------------------
# Parámetros del modelo
# ---------------------------------------------------------------------------
VEL_COMERCIAL_KMH = 26.0   # velocidad comercial supuesta del bus troncal
FACTOR_RECORRIDO = 1.2     # la vía real es más larga que la línea recta
TIEMPO_PARADA_MIN = 0.5    # tiempo de detención por estación
VEL_PEATON_KMH = 4.5
FACTOR_PEATON = 1.3
PENALIZACION_TRANSBORDO_MIN = 4.0
DEMORA_CONGESTION_MIN = 4.0

# ---------------------------------------------------------------------------
# Estaciones: nombre -> (latitud, longitud)   [coordenadas aproximadas]
# ---------------------------------------------------------------------------
ESTACIONES = {
    # Troncal B - Autopista Norte
    "Portal Norte": (4.7546, -74.0462),
    "Toberín": (4.7465, -74.0480),
    "Calle 146": (4.7275, -74.0465),
    "Alcalá": (4.7210, -74.0495),
    "Calle 127": (4.7045, -74.0530),
    "Calle 100": (4.6866, -74.0565),
    "Calle 85": (4.6720, -74.0580),
    "Héroes": (4.6667, -74.0597),
    # Troncal A - Caracas
    "Calle 76": (4.6620, -74.0610),
    "Calle 72": (4.6566, -74.0631),
    "Calle 57": (4.6440, -74.0648),
    "Calle 45": (4.6330, -74.0668),
    "Calle 26": (4.6170, -74.0733),
    "Calle 19": (4.6100, -74.0757),
    "Av. Jiménez": (4.6040, -74.0778),
    "Tercer Milenio": (4.5975, -74.0815),
    # Troncal H - Caracas Sur
    "Hospital": (4.5905, -74.0870),
    "Restrepo": (4.5845, -74.0980),
    "Olaya": (4.5785, -74.1040),
    "Quiroga": (4.5715, -74.1110),
    "Calle 40 Sur": (4.5660, -74.1150),
    "Santa Lucía": (4.5595, -74.1210),
    "Molinos": (4.5475, -74.1220),
    "Portal Usme": (4.5310, -74.1180),
    "Portal Tunal": (4.5765, -74.1310),
    # Troncal F - Américas
    "De La Sabana": (4.6060, -74.0850),
    "Ricaurte": (4.6120, -74.0950),
    "Puente Aranda": (4.6230, -74.1120),
    "Marsella": (4.6260, -74.1330),
    "Banderas": (4.6315, -74.1460),
    "Patio Bonito": (4.6380, -74.1700),
    "Portal Américas": (4.6290, -74.1790),
    # Troncal E - NQS Central
    "NQS Calle 75": (4.6680, -74.0765),
    "Av. Chile": (4.6600, -74.0770),
    "Simón Bolívar": (4.6510, -74.0785),
    "Campín": (4.6460, -74.0790),
    "U. Nacional": (4.6375, -74.0820),
    "Av. El Dorado": (4.6290, -74.0870),
    "CAD": (4.6220, -74.0900),
    "Paloquemao": (4.6170, -74.0920),
    # Troncal G - NQS Sur
    "Comuneros": (4.6050, -74.1000),
    "Santa Isabel": (4.5995, -74.1050),
    "NQS Calle 38A Sur": (4.5950, -74.1200),
    "Alquería": (4.5940, -74.1310),
    "Venecia": (4.5900, -74.1420),
    "Portal Sur": (4.5940, -74.1570),
    # Troncal C - Suba
    "Portal Suba": (4.7465, -74.0960),
    "21 Ángeles": (4.7370, -74.0905),
    "Suba Av. Boyacá": (4.7230, -74.0820),
    "Niza Calle 127": (4.7110, -74.0730),
    "Suba Calle 100": (4.6925, -74.0700),
    "Rionegro": (4.6810, -74.0730),
    "San Martín": (4.6745, -74.0750),
    # Troncal D - Calle 80
    "Portal 80": (4.7105, -74.1110),
    "Av. Cali": (4.7030, -74.1020),
    "Minuto de Dios": (4.6940, -74.0880),
    "Av. 68": (4.6830, -74.0750),
    "Polo": (4.6720, -74.0700),
    # Troncal K - Calle 26 (El Dorado)
    "Portal Eldorado": (4.6825, -74.1210),
    "Normandía": (4.6680, -74.1090),
    "El Tiempo": (4.6520, -74.1000),
    "CAN": (4.6420, -74.0940),
    "Gobernación": (4.6360, -74.0915),
    "Centro Memoria": (4.6180, -74.0770),
    "Universidades": (4.6060, -74.0665),
    # Troncal J - Eje Ambiental
    "Las Aguas": (4.6025, -74.0680),
    "Museo del Oro": (4.6018, -74.0725),
}

# Secuencia de estaciones por troncal (cada par consecutivo es un tramo)
TRONCALES = {
    "B (Autonorte)": ["Portal Norte", "Toberín", "Calle 146", "Alcalá", "Calle 127",
                      "Calle 100", "Calle 85", "Héroes"],
    "A (Caracas)": ["Héroes", "Calle 76", "Calle 72", "Calle 57", "Calle 45", "Calle 26",
                    "Calle 19", "Av. Jiménez", "Tercer Milenio"],
    "H (Caracas Sur)": ["Tercer Milenio", "Hospital", "Restrepo", "Olaya", "Quiroga",
                        "Calle 40 Sur", "Santa Lucía", "Molinos", "Portal Usme"],
    "H (Ramal Tunal)": ["Santa Lucía", "Portal Tunal"],
    "F (Américas)": ["Av. Jiménez", "De La Sabana", "Ricaurte", "Puente Aranda", "Marsella",
                     "Banderas", "Patio Bonito", "Portal Américas"],
    "E (NQS Central)": ["NQS Calle 75", "Av. Chile", "Simón Bolívar", "Campín", "U. Nacional",
                        "Av. El Dorado", "CAD", "Paloquemao", "Ricaurte"],
    "G (NQS Sur)": ["Ricaurte", "Comuneros", "Santa Isabel", "NQS Calle 38A Sur", "Alquería",
                    "Venecia", "Portal Sur"],
    "C (Suba)": ["Portal Suba", "21 Ángeles", "Suba Av. Boyacá", "Niza Calle 127",
                 "Suba Calle 100", "Rionegro", "San Martín", "NQS Calle 75"],
    "D (Calle 80)": ["Portal 80", "Av. Cali", "Minuto de Dios", "Av. 68", "Polo", "Héroes"],
    "K (Calle 26)": ["Portal Eldorado", "Normandía", "El Tiempo", "CAN", "Gobernación",
                     "Av. El Dorado", "Centro Memoria", "Universidades"],
    "J (Eje Ambiental)": ["Universidades", "Las Aguas", "Museo del Oro", "Av. Jiménez"],
}

# Conexiones a pie entre estaciones cercanas de troncales distintas
ENLACES_PEATONALES = [("Centro Memoria", "Calle 26")]

CAMINATA = "Caminata"


# ---------------------------------------------------------------------------
# Cálculos geométricos
# ---------------------------------------------------------------------------
def distancia_km(a, b):
    """Distancia ortodrómica (haversine) entre dos estaciones, en km."""
    (lat1, lon1), (lat2, lon2) = ESTACIONES[a], ESTACIONES[b]
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def minutos_bus(a, b):
    km = distancia_km(a, b) * FACTOR_RECORRIDO
    return round(km / VEL_COMERCIAL_KMH * 60 + TIEMPO_PARADA_MIN, 2)


def minutos_caminata(a, b):
    km = distancia_km(a, b) * FACTOR_PEATON
    return round(km / VEL_PEATON_KMH * 60, 2)


# ---------------------------------------------------------------------------
# Reglas lógicas
# ---------------------------------------------------------------------------
def reglas_del_sistema():
    return [
        # --- Estrato 0: conocimiento estructural (sin negación) ---
        Regla("R1", [("tramo", "?a", "?b", "?t", "?m")],
              ("conexion", "?a", "?b", "?t", "?m"),
              "un tramo de troncal conecta A con B", 0),
        Regla("R2", [("tramo", "?a", "?b", "?t", "?m")],
              ("conexion", "?b", "?a", "?t", "?m"),
              "los tramos son bidireccionales (simetría)", 0),
        Regla("R3", [("enlace_peatonal", "?a", "?b", "?m")],
              ("conexion", "?a", "?b", CAMINATA, "?m"),
              "un enlace peatonal conecta A con B a pie", 0),
        Regla("R4", [("enlace_peatonal", "?a", "?b", "?m")],
              ("conexion", "?b", "?a", CAMINATA, "?m"),
              "los enlaces peatonales son bidireccionales", 0),
        Regla("R5", [("conexion", "?a", "?b", "?t", "?m"), ("distinto", "?t", CAMINATA)],
              ("sirve", "?t", "?a"),
              "si una troncal sale de una estación, la troncal sirve esa estación", 0),
        Regla("R6", [("sirve", "?t1", "?x"), ("sirve", "?t2", "?x"), ("distinto", "?t1", "?t2")],
              ("transferencia", "?x", "?t1", "?t2"),
              "una estación servida por dos troncales permite transbordo", 0),
        Regla("R7", [("congestionada", "?x"), ("parametro", "demora_congestion", "?d")],
              ("demora", "?x", "?d"),
              "una estación congestionada añade demora", 0),
        # --- Estrato 1: reglas con negación por fallo ---
        Regla("R8", [("conexion", "?a", "?b", "?t", "?m"),
                     ("no", ("cerrada", "?a")), ("no", ("cerrada", "?b"))],
              ("transitable", "?a", "?b", "?t", "?m"),
              "una conexión es transitable si ninguno de sus extremos está cerrado", 1),
    ]


def construir_base(cerradas=(), congestionadas=(),
                   penalizacion_transbordo=PENALIZACION_TRANSBORDO_MIN, inferir=True,
                   traza=None):
    """Crea la base de conocimiento (hechos + reglas) y, si se pide,
    ejecuta el motor de inferencia para deducir el conocimiento derivado."""
    bc = BaseConocimiento()

    for nombre, (lat, lon) in ESTACIONES.items():
        bc.afirmar(("estacion", nombre, lat, lon))
        if nombre.startswith("Portal"):
            bc.afirmar(("portal", nombre))

    for troncal, secuencia in TRONCALES.items():
        for a, b in zip(secuencia, secuencia[1:]):
            bc.afirmar(("tramo", a, b, troncal, minutos_bus(a, b)))

    for a, b in ENLACES_PEATONALES:
        bc.afirmar(("enlace_peatonal", a, b, minutos_caminata(a, b)))

    for x in cerradas:
        bc.afirmar(("cerrada", x))
    for x in congestionadas:
        bc.afirmar(("congestionada", x))

    bc.afirmar(("parametro", "penalizacion_transbordo", penalizacion_transbordo))
    bc.afirmar(("parametro", "demora_congestion", DEMORA_CONGESTION_MIN))
    bc.afirmar(("parametro", "vel_maxima_kmh", VEL_COMERCIAL_KMH))

    for regla in reglas_del_sistema():
        bc.agregar_regla(regla)

    if inferir:
        bc.inferir(traza)
    return bc
