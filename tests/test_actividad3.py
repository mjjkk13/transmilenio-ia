"""Pruebas unitarias de la Actividad 3 (aprendizaje supervisado).

Ejecutar desde la raíz del repositorio:
    python -m unittest tests.test_actividad3 -v
"""

import os
import sys
import unittest

import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "actividad3_supervisado"))

from datos.generar_datos import generar  # noqa: E402
import modelo_congestion as mc  # noqa: E402
import predecir_y_rutear as pr  # noqa: E402
from sistema.base_conocimiento import ESTACIONES  # noqa: E402


class TestDatos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = mc.cargar_datos()

    def test_t01_tamano_esperado(self):
        # 67 estaciones x 28 días x 18 horas
        self.assertEqual(len(self.df), 67 * 28 * 18)

    def test_t02_sin_nulos_ni_duplicados(self):
        self.assertFalse(self.df.isna().any().any())
        self.assertFalse(self.df.duplicated(["fecha", "hora", "estacion"]).any())

    def test_t03_estaciones_iguales_a_la_red_de_la_actividad2(self):
        self.assertEqual(set(self.df["estacion"]), set(ESTACIONES))

    def test_t04_rangos_validos(self):
        self.assertTrue(self.df["hora"].between(5, 22).all())
        self.assertTrue((self.df[["entradas", "salidas"]] >= 0).all().all())
        self.assertTrue(set(self.df["nivel_congestion"]) == set(mc.CLASES))
        self.assertTrue(self.df["lluvia"].isin([0, 1]).all())

    def test_t05_etiqueta_coherente_con_ocupacion(self):
        bajo = self.df[self.df["nivel_congestion"] == "bajo"]["ocupacion"]
        alto = self.df[self.df["nivel_congestion"] == "alto"]["ocupacion"]
        # la ocupación se guarda redondeada a 3 decimales
        self.assertTrue((bajo <= 0.5505).all())
        self.assertTrue((alto >= 0.8995).all())

    def test_t06_generador_reproducible(self):
        _, a, _ = generar(semilla=2026, guardar=False)
        guardado = pd.read_csv(os.path.join(mc.DATOS, "observaciones_congestion.csv"))
        self.assertTrue(a.reset_index(drop=True).equals(guardado))

    def test_t07_sin_fuga_de_informacion(self):
        X, _ = mc.matriz_x_y(self.df)
        for col in mc.VARIABLES_EXCLUIDAS + [mc.OBJETIVO]:
            self.assertNotIn(col, X.columns)


class TestModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.arbol = mc.entrenar_y_evaluar(guardar=False, verbose=False)
        cls.tabla = {f["modelo"].split(" (")[0] if f["modelo"].startswith("Árbol de decisión (")
                     else f["modelo"]: f for f in cls.res["comparacion"]}

    def test_t08_particion_80_20(self):
        self.assertEqual(self.res["n_entrenamiento"] + self.res["n_prueba"], self.res["n_total"])
        self.assertAlmostEqual(self.res["n_prueba"] / self.res["n_total"], 0.20, places=2)

    def test_t09_arbol_supera_linea_base(self):
        base = self.tabla["Línea base (clase más frecuente)"]["f1_macro"]
        arbol = self.tabla["Árbol de decisión"]["f1_macro"]
        self.assertGreater(arbol, base + 0.30)

    def test_t10_detecta_congestion_alta(self):
        self.assertGreaterEqual(self.tabla["Árbol de decisión"]["recall_alto"], 0.80)

    def test_t11_matriz_confusion_suma_prueba(self):
        total = sum(sum(f) for f in self.res["matriz_confusion"]["valores"])
        self.assertEqual(total, self.res["n_prueba"])

    def test_t12_predice_solo_clases_validas(self):
        X, _ = mc.matriz_x_y(mc.cargar_datos().head(500))
        self.assertTrue(set(self.arbol.predict(X)) <= set(mc.CLASES))

    def test_t13_entrenamiento_determinista(self):
        res2, _ = mc.entrenar_y_evaluar(guardar=False, verbose=False)
        self.assertEqual(res2["comparacion"], self.res["comparacion"])


class TestIntegracionRutas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = pr.entrenar_modelo_final()

    def test_t14_madrugada_domingo_sin_congestion_alta(self):
        pred = pr.predecir_congestion(self.modelo, hora=6, dia="domingo")
        self.assertEqual(len(pred), 67)
        self.assertEqual((pred["nivel_predicho"] == "alto").sum(), 0)

    def test_t15_hora_pico_mas_congestion_que_valle(self):
        pico = (pr.predecir_congestion(self.modelo, 7)["nivel_predicho"] != "bajo").sum()
        valle = (pr.predecir_congestion(self.modelo, 21)["nivel_predicho"] != "bajo").sum()
        self.assertGreater(pico, valle)

    def test_t16_congestion_nunca_mejora_la_ruta(self):
        altas = list(pr.predecir_congestion(self.modelo, 18).query("nivel_predicho == 'alto'")["estacion"])
        sin, con = pr.comparar_rutas("Portal Usme", "CAN", altas)
        self.assertTrue(sin.encontrado and con.encontrado)
        self.assertGreaterEqual(con.costo_min, sin.costo_min)

    def test_t17_la_ruta_cambia_para_evitar_congestion(self):
        altas = list(pr.predecir_congestion(self.modelo, 18).query("nivel_predicho == 'alto'")["estacion"])
        sin, con = pr.comparar_rutas("Portal Usme", "CAN", altas)
        self.assertNotEqual(sin.estaciones, con.estaciones)


if __name__ == "__main__":
    unittest.main(verbosity=2)
