"""
Actividad 3 — Uso del modelo supervisado dentro del sistema de rutas (Actividad 2).

1. Entrena el árbol de decisión con todos los datos.
2. Predice el nivel de congestión de las 67 estaciones para el escenario pedido
   (tipo de día, hora, lluvia).
3. Las estaciones con nivel "alto" se pasan como hechos congestionada(X) a la base
   de conocimiento de la Actividad 2; la regla R7 les suma demora y A* recalcula
   la mejor ruta.

Ejemplos:
  python actividad3_supervisado/predecir_y_rutear.py -o "Portal Usme" -d "CAN" --hora 18
  python actividad3_supervisado/predecir_y_rutear.py -o "Portal Suba" -d "Universidades" --hora 17 --lluvia
  python actividad3_supervisado/predecir_y_rutear.py -o "Portal Sur" -d "Calle 100" --hora 10 --dia sabado
  python actividad3_supervisado/predecir_y_rutear.py -o "Portal Suba" -d "Campín" --hora 19 --dia sabado --evento
"""

import argparse
import os
import sys

import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
sys.path.insert(0, AQUI)

from modelo_congestion import cargar_datos, matriz_x_y, modelo_arbol, DATOS  # noqa: E402
from datos.generar_datos import ESTACIONES_EVENTO  # noqa: E402
from main import resolver_estacion  # noqa: E402  (misma validación de nombres que la Act. 2)
from sistema.base_conocimiento import ESTACIONES, construir_base  # noqa: E402
from sistema.busqueda import PlanificadorRutas, instrucciones  # noqa: E402

DIAS = {"habil": ("habil", 2), "sabado": ("sabado", 5), "domingo": ("festivo_domingo", 6)}


def entrenar_modelo_final():
    X, y = matriz_x_y(cargar_datos())
    return modelo_arbol(max_depth=None, min_samples_leaf=20).fit(X, y)


def escenario(hora, dia="habil", lluvia=False, evento=False):
    """Construye una fila por estación con las variables que el modelo necesita."""
    est = pd.read_csv(os.path.join(DATOS, "estaciones_atributos.csv"))
    tipo_dia, dia_semana = DIAS[dia]
    est = est.assign(hora=hora, tipo_dia=tipo_dia, dia_semana=dia_semana, lluvia=int(lluvia))
    # un evento (concierto, partido) solo afecta a las estaciones cercanas al escenario
    est["evento"] = (est["estacion"].isin(ESTACIONES_EVENTO) & evento).astype(int)
    return est


def predecir_congestion(modelo, hora, dia="habil", lluvia=False, evento=False):
    esc = escenario(hora, dia, lluvia, evento)
    X = esc[list(modelo.feature_names_in_)]
    esc["nivel_predicho"] = modelo.predict(X)
    return esc[["estacion", "nivel_predicho"]]


def comparar_rutas(origen, destino, congestionadas):
    sin = PlanificadorRutas(construir_base()).a_estrella(origen, destino)
    con = PlanificadorRutas(construir_base(congestionadas=congestionadas)).a_estrella(origen, destino)
    return sin, con


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--origen", required=True)
    p.add_argument("-d", "--destino", required=True)
    p.add_argument("--hora", type=int, required=True, choices=range(5, 23), metavar="5..22")
    p.add_argument("--dia", choices=DIAS.keys(), default="habil")
    p.add_argument("--lluvia", action="store_true")
    p.add_argument("--evento", action="store_true",
                   help="evento en El Campín / Movistar Arena (afecta a " + ", ".join(ESTACIONES_EVENTO) + ")")
    a = p.parse_args(argv)
    try:
        a.origen = resolver_estacion(a.origen, ESTACIONES)
        a.destino = resolver_estacion(a.destino, ESTACIONES)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    modelo = entrenar_modelo_final()
    pred = predecir_congestion(modelo, a.hora, a.dia, a.lluvia, a.evento)
    altas = sorted(pred.loc[pred["nivel_predicho"] == "alto", "estacion"])
    print(f"Escenario: día {a.dia}, {a.hora}:00, lluvia={'sí' if a.lluvia else 'no'}, "
          f"evento={'sí' if a.evento else 'no'}")
    print("Niveles predichos:", pred["nivel_predicho"].value_counts().to_dict())
    print(f"Estaciones con congestión ALTA ({len(altas)}): {', '.join(altas) if altas else 'ninguna'}")

    sin, con = comparar_rutas(a.origen, a.destino, altas)
    for titulo, r in (("Ruta sin considerar congestión", sin), ("Ruta con la congestión predicha", con)):
        print(f"\n=== {titulo} ===")
        print(" -> ".join(r.estaciones))
        for i, paso in enumerate(instrucciones(r), 1):
            print(f"  {i}. {paso}")
        print(f"Tiempo estimado: {r.costo_min:.1f} min | Transbordos: {r.transbordos}")
    # la demora (regla R7) se cobra al LLEGAR a una estación, por eso no cuenta el origen
    afectadas = [e for e in con.estaciones[1:] if e in altas]
    print(f"\nEstaciones congestionadas por las que pasa la ruta elegida (+4 min c/u): "
          f"{', '.join(afectadas) or 'ninguna'}")
    if con.estaciones != sin.estaciones:
        print("El sistema CAMBIÓ la ruta para evitar estaciones congestionadas.")
    print(f"Diferencia de tiempo: {con.costo_min - sin.costo_min:+.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
