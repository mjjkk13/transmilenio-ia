"""Pruebas unitarias de la Actividad 4 (aprendizaje no supervisado).

Ejecutar desde la raíz del repositorio:
    python -m unittest tests.test_actividad4 -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "actividad4_no_supervisado"))

import agrupamiento_estaciones as ag  # noqa: E402
from sistema.base_conocimiento import ESTACIONES  # noqa: E402


class TestDatosYCaracteristicas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = ag.cargar_datos()
        cls.X = ag.caracteristicas(cls.df)

    def test_t01_una_fila_por_estacion(self):
        self.assertEqual(len(self.df), 67)
        self.assertEqual(set(self.df["estacion"]), set(ESTACIONES))
        self.assertFalse(self.df["estacion"].duplicated().any())

    def test_t02_totales_coinciden_con_columnas_horarias(self):
        ent = self.df[[f"ent_h{h:02d}" for h in ag.HORAS]].sum(axis=1)
        self.assertTrue(np.allclose(ent, self.df["entradas_dia"], atol=1.0))

    def test_t03_proporciones_suman_uno(self):
        pe = self.X[[c for c in self.X.columns if c.startswith("p_ent")]].sum(axis=1)
        ps = self.X[[c for c in self.X.columns if c.startswith("p_sal")]].sum(axis=1)
        self.assertTrue(np.allclose(pe, 1) and np.allclose(ps, 1))

    def test_t04_numero_de_caracteristicas(self):
        self.assertEqual(self.X.shape, (67, 37))
        self.assertFalse(self.X.isna().any().any())

    def test_t05_no_usa_la_etiqueta_de_uso_del_suelo(self):
        self.assertNotIn("uso_suelo", self.X.columns)


class TestAgrupamiento(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.res, cls.df = ag.agrupar(guardar=False, verbose=False)
        cls.res4, cls.df4 = ag.agrupar(k=4, guardar=False, verbose=False)

    def test_t06_k_elegido_es_el_de_maxima_silueta(self):
        mejor = max(self.res["exploracion_k"], key=lambda f: f["silueta"])
        self.assertEqual(self.res["k_elegido"], mejor["k"])

    def test_t07_inercia_decrece_con_k(self):
        inercias = [f["inercia"] for f in self.res["exploracion_k"]]
        self.assertTrue(all(a > b for a, b in zip(inercias, inercias[1:])))

    def test_t08_todas_las_estaciones_asignadas(self):
        self.assertEqual(sum(g["n_estaciones"] for g in self.res["grupos"]), 67)
        self.assertTrue(all(g["n_estaciones"] > 0 for g in self.res["grupos"]))

    def test_t09_silueta_aceptable(self):
        # > 0.5 se considera una estructura de grupos razonable
        self.assertGreater(self.res["silueta_kmeans"], 0.5)

    def test_t10_kmeans_y_jerarquico_coinciden(self):
        self.assertGreaterEqual(self.res["ari_kmeans_vs_jerarquico"], 0.9)

    def test_t11_portales_en_grupo_residencial(self):
        portales = self.df[self.df["es_portal"] == 1]["tipo_aprendido"]
        self.assertTrue(portales.str.startswith("Origen residencial").all())

    def test_t12_resultado_reproducible(self):
        res_b, _ = ag.agrupar(guardar=False, verbose=False)
        self.assertEqual([g["estaciones"] for g in res_b["grupos"]],
                         [g["estaciones"] for g in self.res["grupos"]])

    def test_t13_con_k4_aparecen_oficinas_y_universidades_separadas(self):
        nombres = {g["nombre"] for g in self.res4["grupos"]}
        self.assertIn("Destino laboral (oficinas)", nombres)
        self.assertIn("Destino de estudio (universidades)", nombres)
        uni = self.df4[self.df4["estacion"] == "U. Nacional"]["tipo_aprendido"].iloc[0]
        self.assertEqual(uni, "Destino de estudio (universidades)")

    def test_t14_validacion_externa_coherente(self):
        self.assertGreater(self.res["ari_kmeans_vs_uso_suelo"], 0.7)

    def test_t15_guarda_archivos_de_resultados(self):
        ag.agrupar(guardar=True, verbose=False, carpeta=self.tmp)
        for f in ("metricas.json", "estaciones_agrupadas.csv", "eleccion_k.png",
                  "perfiles_por_grupo.png", "pca_grupos.png", "dendrograma.png", "mapa_grupos.png"):
            self.assertTrue(os.path.exists(os.path.join(self.tmp, f)), f)


if __name__ == "__main__":
    unittest.main(verbosity=2)
