"""
Estrategias de búsqueda sobre el conocimiento deducido por el motor de reglas.

Espacio de estados:
  estado = (estación, troncal en la que se viaja)
  Se incluye la troncal en el estado para poder penalizar los transbordos.

Operadores (sucesores): cada hecho deducido transitable(E, N, T, M) genera
el paso E -> N por la troncal T con costo M minutos, más
  + penalización de transbordo si se cambia a otra troncal
  + demora(N, D) si la estación de llegada está congestionada.

Algoritmos:
  A*           f(n) = g(n) + h(n)   (búsqueda heurística informada, óptima)
  UCS/Dijkstra f(n) = g(n)          (no informada, óptima)
  Voraz        f(n) = h(n)          (informada, no garantiza óptimo)
  BFS          menor número de estaciones (ignora tiempos)

Heurística h(n): distancia en línea recta hasta el destino recorrida a la
velocidad comercial máxima del modelo. Es ADMISIBLE porque ningún tramo
puede recorrerse más rápido que en línea recta a esa velocidad (cada tramo
real es ≥ distancia recta × 1,2 / velocidad + parada) y CONSISTENTE por la
desigualdad triangular.
"""

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field

from .base_conocimiento import CAMINATA, distancia_km


@dataclass
class Resultado:
    algoritmo: str
    encontrado: bool
    camino: list = field(default_factory=list)      # [(estación, troncal_usada_para_llegar)]
    costo_min: float = 0.0
    nodos_expandidos: int = 0
    nodos_generados: int = 0
    transbordos: int = 0
    tiempo_ms: float = 0.0

    @property
    def estaciones(self):
        return [e for e, _ in self.camino]


class PlanificadorRutas:
    def __init__(self, base):
        self.bc = base
        self.penalizacion = self._parametro("penalizacion_transbordo", 0.0)
        self.vmax = self._parametro("vel_maxima_kmh", 26.0)
        self.demoras = {l["?x"]: l["?d"] for l in base.consultar(("demora", "?x", "?d"))}
        # lista de adyacencia construida desde los hechos deducidos transitable/4
        self.adyacencia = {}
        for l in base.consultar(("transitable", "?a", "?b", "?t", "?m")):
            self.adyacencia.setdefault(l["?a"], []).append((l["?b"], l["?t"], l["?m"]))
        for vecinos in self.adyacencia.values():
            vecinos.sort()

    def _parametro(self, nombre, defecto):
        r = self.bc.consultar(("parametro", nombre, "?v"))
        return r[0]["?v"] if r else defecto

    # ---------------- utilidades ----------------
    def estaciones(self):
        return sorted(l["?n"] for l in self.bc.consultar(("estacion", "?n", "?la", "?lo")))

    def heuristica(self, estacion, destino):
        return distancia_km(estacion, destino) / self.vmax * 60

    def costo_paso(self, troncal_actual, troncal_nueva, minutos, llegada):
        costo = minutos
        if (troncal_actual is not None and troncal_nueva != CAMINATA
                and troncal_nueva != troncal_actual):
            costo += self.penalizacion
        costo += self.demoras.get(llegada, 0.0)
        return costo

    def sucesores(self, estado):
        estacion, troncal = estado
        for vecino, t, m in self.adyacencia.get(estacion, []):
            yield (vecino, t), self.costo_paso(troncal, t, m, vecino)

    @staticmethod
    def _contar_transbordos(camino):
        lineas = [t for _, t in camino[1:] if t != CAMINATA]
        return sum(1 for x, y in zip(lineas, lineas[1:]) if x != y)

    def _validar(self, origen, destino):
        for e in (origen, destino):
            if not self.bc.consultar(("estacion", e, "?la", "?lo")):
                raise ValueError(f"La estación '{e}' no existe en la base de conocimiento")
            if self.bc.existe(("cerrada", e)):
                raise ValueError(f"La estación '{e}' está cerrada")

    # ---------------- búsqueda de mejor-primero genérica ----------------
    def _mejor_primero(self, origen, destino, nombre, usar_g, usar_h):
        self._validar(origen, destino)
        inicio_t = time.perf_counter()
        contador = itertools.count()          # desempate estable (FIFO)
        inicio = (origen, None)
        g = {inicio: 0.0}
        padre = {inicio: None}
        h0 = self.heuristica(origen, destino) if usar_h else 0.0
        frontera = [(h0, next(contador), inicio)]
        cerrados = set()
        expandidos, generados = 0, 1

        while frontera:
            _, _, estado = heapq.heappop(frontera)
            if estado in cerrados:
                continue
            if estado[0] == destino:
                return self._armar(nombre, estado, padre, g[estado],
                                   expandidos, generados, inicio_t)
            cerrados.add(estado)
            expandidos += 1
            for sucesor, costo in self.sucesores(estado):
                nuevo_g = g[estado] + costo
                if sucesor in cerrados:
                    continue
                if sucesor not in g or nuevo_g < g[sucesor]:
                    g[sucesor] = nuevo_g
                    padre[sucesor] = estado
                    f = (nuevo_g if usar_g else 0.0) + \
                        (self.heuristica(sucesor[0], destino) if usar_h else 0.0)
                    heapq.heappush(frontera, (f, next(contador), sucesor))
                    generados += 1
        return Resultado(nombre, False, nodos_expandidos=expandidos, nodos_generados=generados,
                         tiempo_ms=(time.perf_counter() - inicio_t) * 1000)

    def _armar(self, nombre, estado, padre, costo, expandidos, generados, inicio_t):
        camino = []
        while estado is not None:
            camino.append(estado)
            estado = padre[estado]
        camino.reverse()
        return Resultado(nombre, True, camino, round(costo, 2), expandidos, generados,
                         self._contar_transbordos(camino),
                         (time.perf_counter() - inicio_t) * 1000)

    def a_estrella(self, origen, destino):
        return self._mejor_primero(origen, destino, "A*", usar_g=True, usar_h=True)

    def costo_uniforme(self, origen, destino):
        return self._mejor_primero(origen, destino, "Costo uniforme (Dijkstra)", True, False)

    def voraz(self, origen, destino):
        return self._mejor_primero(origen, destino, "Voraz (primero el mejor)", False, True)

    # ---------------- búsqueda en amplitud ----------------
    def amplitud(self, origen, destino):
        """BFS sobre estaciones: minimiza el número de estaciones, no el tiempo."""
        self._validar(origen, destino)
        inicio_t = time.perf_counter()
        padre = {origen: (None, None)}
        cola = deque([origen])
        expandidos = 0
        while cola:
            actual = cola.popleft()
            if actual == destino:
                break
            expandidos += 1
            for vecino, t, _ in self.adyacencia.get(actual, []):
                if vecino not in padre:
                    padre[vecino] = (actual, t)
                    cola.append(vecino)
        if destino not in padre:
            return Resultado("Amplitud (BFS)", False, nodos_expandidos=expandidos)
        camino, e = [], destino
        while e is not None:
            anterior, t = padre[e]
            camino.append((e, t))
            e = anterior
        camino.reverse()
        # costo real del camino encontrado, con las mismas reglas de costo
        costo, linea = 0.0, None
        for (a, _), (b, t) in zip(camino, camino[1:]):
            m = min(mm for v, tt, mm in self.adyacencia[a] if v == b and tt == t)
            costo += self.costo_paso(linea, t, m, b)
            if t != CAMINATA:
                linea = t
        return Resultado("Amplitud (BFS)", True, camino, round(costo, 2), expandidos,
                         len(padre), self._contar_transbordos(camino),
                         (time.perf_counter() - inicio_t) * 1000)

    def buscar(self, origen, destino, algoritmo="astar"):
        funciones = {"astar": self.a_estrella, "ucs": self.costo_uniforme,
                     "voraz": self.voraz, "bfs": self.amplitud}
        return funciones[algoritmo](origen, destino)


def instrucciones(resultado):
    """Convierte el camino en indicaciones legibles agrupadas por troncal."""
    if not resultado.encontrado:
        return ["No existe una ruta transitable entre las estaciones indicadas."]
    camino = resultado.camino
    if len(camino) == 1:
        return [f"Ya se encuentra en {camino[0][0]}."]
    pasos, i = [], 1
    while i < len(camino):
        troncal = camino[i][1]
        desde = camino[i - 1][0]
        j = i
        while j + 1 < len(camino) and camino[j + 1][1] == troncal:
            j += 1
        n = j - i + 1
        if troncal == CAMINATA:
            pasos.append(f"Camine desde {desde} hasta {camino[j][0]}.")
        else:
            verbo = "Tome" if not pasos else "Haga transbordo y tome"
            pasos.append(f"{verbo} la troncal {troncal} en {desde} y baje en {camino[j][0]} "
                         f"({n} {'estación' if n == 1 else 'estaciones'}).")
        i = j + 1
    return pasos
