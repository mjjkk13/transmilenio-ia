"""
Sistema inteligente para encontrar la mejor ruta entre dos estaciones de
TransMilenio (Bogotá) a partir de una base de conocimiento en reglas lógicas.

Ejemplos:
  python main.py --origen "Portal Norte" --destino "Portal Américas"
  python main.py -o "Portal Suba" -d "Universidades" --comparar
  python main.py -o "Portal 80" -d "Portal Usme" --cerrar "Av. Jiménez" --explicar
  python main.py --listar
  python main.py --reglas
  python main.py            (modo interactivo)
"""

import argparse
import difflib
import sys
import unicodedata

from sistema.base_conocimiento import TRONCALES, construir_base
from sistema.busqueda import PlanificadorRutas, instrucciones

ALGORITMOS = {"astar": "A*", "ucs": "Costo uniforme", "voraz": "Voraz", "bfs": "Amplitud"}


def normalizar(texto):
    sin_tildes = unicodedata.normalize("NFD", texto)
    sin_tildes = "".join(c for c in sin_tildes if unicodedata.category(c) != "Mn")
    return " ".join(sin_tildes.lower().replace(".", " ").split())


def resolver_estacion(nombre, estaciones):
    """Acepta nombres sin tildes o con mayúsculas distintas y sugiere parecidos."""
    mapa = {normalizar(e): e for e in estaciones}
    clave = normalizar(nombre)
    if clave in mapa:
        return mapa[clave]
    parecidas = difflib.get_close_matches(clave, mapa.keys(), n=3, cutoff=0.6)
    sugerencia = ", ".join(mapa[p] for p in parecidas) or "use --listar para ver las estaciones"
    raise ValueError(f"Estación desconocida: '{nombre}'. ¿Quiso decir: {sugerencia}?")


def imprimir_resultado(r, mostrar_camino=True):
    print(f"\n=== {r.algoritmo} ===")
    if not r.encontrado:
        print("No se encontró una ruta transitable.")
        print(f"Nodos expandidos: {r.nodos_expandidos}")
        return
    if mostrar_camino:
        print("Recorrido: " + " -> ".join(r.estaciones))
        print("Indicaciones:")
        for i, paso in enumerate(instrucciones(r), 1):
            print(f"  {i}. {paso}")
    print(f"Tiempo estimado: {r.costo_min:.1f} min | Estaciones recorridas: {len(r.camino) - 1} "
          f"| Transbordos: {r.transbordos}")
    print(f"Nodos expandidos: {r.nodos_expandidos} | Nodos generados: {r.nodos_generados} "
          f"| Tiempo de cómputo: {r.tiempo_ms:.2f} ms")


def explicar_ruta(bc, r):
    print("\n=== Explicación (encadenamiento de reglas que justifica la ruta) ===")
    for (a, _), (b, t) in zip(r.camino, r.camino[1:]):
        hechos = [h for h in bc.consultar(("transitable", a, b, t, "?m"))]
        hecho = ("transitable", a, b, t, hechos[0]["?m"])
        for linea in bc.explicar(hecho, max_nivel=2):
            print(linea)
    for k in range(1, len(r.camino) - 1):
        estacion, t1 = r.camino[k]
        t2 = r.camino[k + 1][1]
        if t1 != t2 and bc.existe(("transferencia", estacion, t1, t2)):
            print(f"• transferencia({estacion}, {t1}, {t2})  [deducido por R6: "
                  f"la estación es servida por ambas troncales]")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):      # tildes y símbolos en la consola de Windows
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Planeador de rutas TransMilenio basado en reglas")
    p.add_argument("-o", "--origen")
    p.add_argument("-d", "--destino")
    p.add_argument("-a", "--algoritmo", choices=ALGORITMOS, default="astar")
    p.add_argument("--comparar", action="store_true", help="ejecuta los 4 algoritmos")
    p.add_argument("--cerrar", action="append", default=[], metavar="ESTACION",
                   help="marca una estación como cerrada (se puede repetir)")
    p.add_argument("--congestion", action="append", default=[], metavar="ESTACION",
                   help="marca una estación como congestionada (se puede repetir)")
    p.add_argument("--transbordo", type=float, default=4.0,
                   help="penalización en minutos por transbordo (defecto 4)")
    p.add_argument("--explicar", action="store_true", help="muestra las reglas usadas")
    p.add_argument("--listar", action="store_true", help="lista estaciones por troncal")
    p.add_argument("--reglas", action="store_true", help="muestra la base de reglas")
    args = p.parse_args(argv)

    if args.listar:
        for troncal, estaciones in TRONCALES.items():
            print(f"{troncal}: {', '.join(estaciones)}")
        return 0

    todas = construir_base(inferir=False)
    nombres = sorted(h[1] for h in todas.hechos if h[0] == "estacion")
    try:
        cerradas = [resolver_estacion(x, nombres) for x in args.cerrar]
        congestion = [resolver_estacion(x, nombres) for x in args.congestion]
        origen = args.origen or input("Estación de origen: ")
        destino = args.destino or input("Estación de destino: ")
        origen = resolver_estacion(origen, nombres)
        destino = resolver_estacion(destino, nombres)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    traza = []
    bc = construir_base(cerradas, congestion, args.transbordo, traza=traza)

    if args.reglas:
        print("=== Base de reglas ===")
        for r in bc.reglas:
            print(f"{r}\n    ({r.descripcion})")
        print()

    base = sum(1 for h in bc.hechos if h[0] not in
               {"conexion", "sirve", "transferencia", "transitable", "demora"})
    print(f"Base de conocimiento: {base} hechos iniciales, {len(bc.reglas)} reglas, "
          f"{len(bc.justificacion)} hechos deducidos por encadenamiento hacia adelante.")
    for linea in traza:
        print(f"  {linea}")
    if cerradas:
        print(f"Estaciones cerradas: {', '.join(cerradas)}")
    if congestion:
        print(f"Estaciones congestionadas: {', '.join(congestion)}")
    print(f"Consulta: {origen} -> {destino}")

    planificador = PlanificadorRutas(bc)
    try:
        if args.comparar:
            resultados = [planificador.buscar(origen, destino, a) for a in ALGORITMOS]
            for r in resultados:
                imprimir_resultado(r)
            print("\n=== Resumen comparativo ===")
            print(f"{'Algoritmo':<28}{'Min':>7}{'Est.':>6}{'Transb.':>9}{'Expand.':>9}")
            for r in resultados:
                print(f"{r.algoritmo:<28}{r.costo_min:>7.1f}{len(r.camino) - 1:>6}"
                      f"{r.transbordos:>9}{r.nodos_expandidos:>9}")
            principal = resultados[0]
        else:
            principal = planificador.buscar(origen, destino, args.algoritmo)
            imprimir_resultado(principal)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    if args.explicar and principal.encontrado:
        explicar_ruta(bc, principal)
    return 0 if principal.encontrado else 2


if __name__ == "__main__":
    sys.exit(main())
