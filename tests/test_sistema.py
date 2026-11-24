"""
Pruebas unitarias del sistema.  Ejecutar desde la raíz del proyecto:
    python -m unittest discover -s tests -v
"""

import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import resolver_estacion  # noqa: E402
from sistema.base_conocimiento import ESTACIONES, construir_base  # noqa: E402
from sistema.busqueda import PlanificadorRutas  # noqa: E402
from sistema.motor_inferencia import BaseConocimiento, Regla, unificar  # noqa: E402


class TestMotorInferencia(unittest.TestCase):
    def test_unificacion(self):
        self.assertEqual(unificar(("p", "?x", "b"), ("p", "a", "b"), {}), {"?x": "a"})
        self.assertIsNone(unificar(("p", "?x", "?x"), ("p", "a", "b"), {}))

    def test_encadenamiento_transitivo(self):
        """Regla recursiva: alcanzable es la clausura transitiva de arista."""
        bc = BaseConocimiento()
        for h in [("arista", 1, 2), ("arista", 2, 3), ("arista", 3, 4)]:
            bc.afirmar(h)
        bc.agregar_regla(Regla("T1", [("arista", "?a", "?b")], ("alcanzable", "?a", "?b")))
        bc.agregar_regla(Regla("T2", [("alcanzable", "?a", "?b"), ("arista", "?b", "?c")],
                               ("alcanzable", "?a", "?c")))
        bc.inferir()
        self.assertTrue(bc.existe(("alcanzable", 1, 4)))
        self.assertFalse(bc.existe(("alcanzable", 4, 1)))

    def test_negacion_por_fallo(self):
        bc = BaseConocimiento()
        bc.afirmar(("ave", "piolín"))
        bc.afirmar(("ave", "pingüino"))
        bc.afirmar(("no_vuela", "pingüino"))
        bc.agregar_regla(Regla("N1", [("ave", "?x"), ("no", ("no_vuela", "?x"))],
                               ("vuela", "?x"), estrato=1))
        bc.inferir()
        self.assertTrue(bc.existe(("vuela", "piolín")))
        self.assertFalse(bc.existe(("vuela", "pingüino")))


class TestBaseConocimiento(unittest.TestCase):
    def setUp(self):
        self.bc = construir_base()

    def test_simetria_r1_r2(self):
        ida = self.bc.consultar(("conexion", "Calle 100", "Calle 85", "?t", "?m"))
        vuelta = self.bc.consultar(("conexion", "Calle 85", "Calle 100", "?t", "?m"))
        self.assertEqual(len(ida), 1)
        self.assertEqual(ida, vuelta)

    def test_transferencias_r6(self):
        self.assertTrue(self.bc.existe(("transferencia", "Héroes", "B (Autonorte)",
                                        "A (Caracas)")))
        self.assertTrue(self.bc.existe(("transferencia", "Ricaurte", "E (NQS Central)",
                                        "F (Américas)")))
        self.assertFalse(self.bc.consultar(("transferencia", "Calle 72", "?a", "?b")))

    def test_cierre_r8(self):
        bc = construir_base(cerradas=["Calle 45"])
        self.assertFalse(bc.consultar(("transitable", "Calle 45", "?b", "?t", "?m")))
        self.assertFalse(bc.consultar(("transitable", "?a", "Calle 45", "?t", "?m")))

    def test_red_conexa(self):
        p = PlanificadorRutas(self.bc)
        r = None
        for destino in ESTACIONES:
            r = p.amplitud("Portal Norte", destino)
            self.assertTrue(r.encontrado, destino)


class TestBusqueda(unittest.TestCase):
    def setUp(self):
        self.p = PlanificadorRutas(construir_base())

    def test_a_estrella_igual_a_dijkstra(self):
        """A* con heurística admisible encuentra el mismo costo óptimo que UCS."""
        pares = [("Portal Norte", "Portal Américas"), ("Portal Suba", "Universidades"),
                 ("Portal 80", "Portal Usme"), ("Portal Eldorado", "Portal Sur"),
                 ("Portal Tunal", "Portal Norte")]
        for o, d in pares:
            a = self.p.a_estrella(o, d)
            u = self.p.costo_uniforme(o, d)
            self.assertAlmostEqual(a.costo_min, u.costo_min, places=2, msg=f"{o}->{d}")
            self.assertLessEqual(a.nodos_expandidos, u.nodos_expandidos)

    def test_heuristica_admisible_todos_los_pares(self):
        """h(n) nunca supera el costo real óptimo (verificado en todos los pares)."""
        for o, d in itertools.permutations(ESTACIONES, 2):
            real = self.p.costo_uniforme(o, d).costo_min
            self.assertLessEqual(self.p.heuristica(o, d), real + 1e-9, f"{o}->{d}")

    def test_heuristica_consistente(self):
        destino = "Portal Américas"
        for a, vecinos in self.p.adyacencia.items():
            for b, _, m in vecinos:
                self.assertLessEqual(self.p.heuristica(a, destino),
                                     m + self.p.heuristica(b, destino) + 1e-9)

    def test_origen_igual_destino(self):
        r = self.p.a_estrella("Calle 72", "Calle 72")
        self.assertTrue(r.encontrado)
        self.assertEqual(r.costo_min, 0)
        self.assertEqual(r.estaciones, ["Calle 72"])

    def test_desvio_por_cierre(self):
        normal = self.p.a_estrella("Portal Norte", "Portal Américas")
        self.assertIn("Av. Jiménez", normal.estaciones)
        p2 = PlanificadorRutas(construir_base(cerradas=["Av. Jiménez"]))
        desvio = p2.a_estrella("Portal Norte", "Portal Américas")
        self.assertTrue(desvio.encontrado)
        self.assertNotIn("Av. Jiménez", desvio.estaciones)
        self.assertGreaterEqual(desvio.costo_min, normal.costo_min)

    def test_sin_ruta(self):
        """Si se cierra la única salida de un portal no hay ruta."""
        p2 = PlanificadorRutas(construir_base(cerradas=["Toberín"]))
        r = p2.a_estrella("Portal Norte", "Calle 100")
        self.assertFalse(r.encontrado)

    def test_estacion_cerrada_como_origen(self):
        p2 = PlanificadorRutas(construir_base(cerradas=["Calle 72"]))
        with self.assertRaises(ValueError):
            p2.a_estrella("Calle 72", "Héroes")

    def test_bfs_minimiza_estaciones(self):
        for o, d in [("Portal Suba", "Universidades"), ("Portal 80", "Portal Usme")]:
            b = self.p.amplitud(o, d)
            a = self.p.a_estrella(o, d)
            self.assertLessEqual(len(b.camino), len(a.camino))
            self.assertGreaterEqual(b.costo_min, a.costo_min - 1e-9)

    def test_penalizacion_transbordo(self):
        sin = PlanificadorRutas(construir_base(penalizacion_transbordo=0))
        con = PlanificadorRutas(construir_base(penalizacion_transbordo=30))
        r0 = sin.a_estrella("Portal Norte", "Portal Américas")
        r30 = con.a_estrella("Portal Norte", "Portal Américas")
        self.assertLessEqual(r30.transbordos, r0.transbordos)


class TestEntrada(unittest.TestCase):
    def test_nombres_sin_tildes(self):
        nombres = list(ESTACIONES)
        self.assertEqual(resolver_estacion("portal americas", nombres), "Portal Américas")
        self.assertEqual(resolver_estacion("AV JIMENEZ", nombres), "Av. Jiménez")

    def test_sugerencias(self):
        with self.assertRaises(ValueError) as ctx:
            resolver_estacion("Portal Nort", list(ESTACIONES))
        self.assertIn("Portal Norte", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
