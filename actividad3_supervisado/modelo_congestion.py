"""
Actividad 3 — Aprendizaje SUPERVISADO.
Clasificación del nivel de congestión (bajo / medio / alto) de una estación de
TransMilenio para una hora determinada, con árboles de decisión.

Pasos (ciclo visto en clase):
  1. Cargar datos y unir atributos de la estación.
  2. Seleccionar variables: SOLO las que se conocen ANTES de la hora que se quiere
     predecir (estación, hora, día, lluvia, evento). Se excluyen entradas, salidas y
     ocupación porque son las que definen la etiqueta (fuga de información).
  3. Partición estratificada 80 / 20.
  4. Línea base: clase más frecuente (DummyClassifier).
  5. Árbol de decisión: se elige la profundidad con validación cruzada (5 pliegues).
  6. Comparación con regresión logística y bosque aleatorio.
  7. Evaluación en el conjunto de prueba: exactitud, F1 macro, matriz de confusión.
  8. Reglas SI-ENTONCES extraídas del árbol y gráficas en resultados/.

Uso:
  python actividad3_supervisado/modelo_congestion.py              (entrenamiento y evaluación)
  python actividad3_supervisado/modelo_congestion.py --temporal   (validación con la última semana)
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score, recall_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,  # noqa: E402
                                     train_test_split)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
DATOS = os.path.join(RAIZ, "datos")
RESULTADOS = os.path.join(AQUI, "resultados")
SEMILLA = 42
CLASES = ["bajo", "medio", "alto"]

VARIABLES_CATEGORICAS = ["tipo_dia", "tipo_estacion", "zona", "uso_suelo", "troncal_principal"]
VARIABLES_NUMERICAS = ["hora", "dia_semana", "lluvia", "evento", "es_portal",
                       "n_troncales", "capacidad_pax_hora"]
VARIABLES_EXCLUIDAS = ["entradas", "salidas", "ocupacion"]   # definen la etiqueta -> fuga
OBJETIVO = "nivel_congestion"


def cargar_datos():
    obs = pd.read_csv(os.path.join(DATOS, "observaciones_congestion.csv"))
    est = pd.read_csv(os.path.join(DATOS, "estaciones_atributos.csv"))
    df = obs.merge(est, on="estacion", how="left", validate="many_to_one")
    if df[VARIABLES_CATEGORICAS + VARIABLES_NUMERICAS].isna().any().any():
        raise ValueError("Hay valores nulos después de unir los archivos")
    return df


def matriz_x_y(df):
    return df[VARIABLES_CATEGORICAS + VARIABLES_NUMERICAS], df[OBJETIVO]


def preprocesador(escalar=False):
    num = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), VARIABLES_CATEGORICAS),
        ("num", num, VARIABLES_NUMERICAS),
    ], verbose_feature_names_out=False)


def modelo_arbol(max_depth=6, min_samples_leaf=20):
    return Pipeline([
        ("prep", preprocesador()),
        ("arbol", DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                         class_weight="balanced", random_state=SEMILLA)),
    ])


def evaluar(nombre, modelo, X_test, y_test):
    pred = modelo.predict(X_test)
    return {
        "modelo": nombre,
        "exactitud": round(accuracy_score(y_test, pred), 4),
        "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
        # sensibilidad (recall) de la clase "alto": de las horas realmente congestionadas,
        # qué fracción detecta el modelo
        "recall_alto": round(recall_score(y_test, pred, labels=["alto"], average=None)[0], 4),
    }


def entrenar_y_evaluar(df=None, guardar=True, verbose=True):
    df = cargar_datos() if df is None else df
    X, y = matriz_x_y(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA)

    # --- 1) Línea base ---
    base = Pipeline([("prep", preprocesador()), ("dummy", DummyClassifier(strategy="most_frequent"))])
    base.fit(X_tr, y_tr)

    # --- 2) Árbol: búsqueda de la profundidad con validación cruzada ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    grilla = GridSearchCV(modelo_arbol(), {"arbol__max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None]},
                          scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True)
    grilla.fit(X_tr, y_tr)
    arbol = grilla.best_estimator_

    # --- 3) Árbol pequeño (profundidad 3) solo para leer reglas ---
    arbol_legible = modelo_arbol(max_depth=3).fit(X_tr, y_tr)

    # --- 4) Modelos de comparación ---
    logistica = Pipeline([("prep", preprocesador(escalar=True)),
                          ("log", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(X_tr, y_tr)
    bosque = Pipeline([("prep", preprocesador()),
                       ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                     class_weight="balanced", n_jobs=-1,
                                                     random_state=SEMILLA))]).fit(X_tr, y_tr)

    tabla = [evaluar("Línea base (clase más frecuente)", base, X_te, y_te),
             evaluar("Regresión logística", logistica, X_te, y_te),
             evaluar(f"Árbol de decisión (prof. {arbol.named_steps['arbol'].get_depth()})", arbol, X_te, y_te),
             evaluar("Árbol de decisión legible (prof. 3)", arbol_legible, X_te, y_te),
             evaluar("Bosque aleatorio (200 árboles)", bosque, X_te, y_te)]

    pred = arbol.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=CLASES)
    reporte = classification_report(y_te, pred, labels=CLASES, digits=3)
    nombres = list(arbol.named_steps["prep"].get_feature_names_out())
    reglas = export_text(arbol_legible.named_steps["arbol"],
                         feature_names=list(arbol_legible.named_steps["prep"].get_feature_names_out()),
                         show_weights=False, decimals=2)
    imp = (pd.Series(arbol.named_steps["arbol"].feature_importances_, index=nombres)
           .sort_values(ascending=False))
    curva = pd.DataFrame({
        "max_depth": [str(p) for p in grilla.cv_results_["param_arbol__max_depth"]],
        "f1_cv_entrenamiento": np.round(grilla.cv_results_["mean_train_score"], 4),
        "f1_cv_validacion": np.round(grilla.cv_results_["mean_test_score"], 4),
    })

    resultado = {
        "n_total": int(len(df)), "n_entrenamiento": int(len(X_tr)), "n_prueba": int(len(X_te)),
        "distribucion_clases": {k: int(v) for k, v in y.value_counts().items()},
        "mejor_max_depth": grilla.best_params_["arbol__max_depth"],
        "f1_macro_cv_mejor": round(grilla.best_score_, 4),
        "comparacion": tabla,
        "matriz_confusion": {"etiquetas": CLASES, "valores": cm.tolist()},
        "importancia_top10": {k: round(v, 4) for k, v in imp.head(10).items()},
        "curva_profundidad": curva.to_dict(orient="records"),
    }

    if guardar:
        os.makedirs(RESULTADOS, exist_ok=True)
        with open(os.path.join(RESULTADOS, "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(resultado, f, ensure_ascii=False, indent=2)
        with open(os.path.join(RESULTADOS, "reglas_arbol_profundidad3.txt"), "w", encoding="utf-8") as f:
            f.write(reglas)
        with open(os.path.join(RESULTADOS, "reporte_clasificacion.txt"), "w", encoding="utf-8") as f:
            f.write(reporte)
        _graficas(arbol, arbol_legible, cm, imp, curva)

    if verbose:
        print(f"Registros: {len(df)}  (entrenamiento {len(X_tr)}, prueba {len(X_te)})")
        print("Distribución de clases:", resultado["distribucion_clases"])
        print(f"Mejor profundidad (validación cruzada 5 pliegues): {resultado['mejor_max_depth']}"
              f"  F1 macro CV = {resultado['f1_macro_cv_mejor']}")
        print("\nComparación en el conjunto de prueba:")
        print(pd.DataFrame(tabla).to_string(index=False))
        print("\nMatriz de confusión (filas = real, columnas = predicho):", CLASES)
        print(cm)
        print("\n" + reporte)
        print("Reglas del árbol de profundidad 3:\n" + reglas)
    return resultado, arbol


def _graficas(arbol, arbol_legible, cm, imp, curva):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión — árbol de decisión")
    ax.set_xlabel("Nivel predicho"); ax.set_ylabel("Nivel real")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "matriz_confusion.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color="#2b6cb0")
    ax.set_xlabel("Importancia (reducción de impureza de Gini)")
    ax.set_title("Variables más importantes del árbol")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "importancia_variables.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(curva))
    ax.plot(x, curva["f1_cv_entrenamiento"], "o-", label="Entrenamiento")
    ax.plot(x, curva["f1_cv_validacion"], "s-", label="Validación cruzada")
    ax.set_xticks(list(x)); ax.set_xticklabels(curva["max_depth"])
    ax.set_xlabel("Profundidad máxima del árbol (None = sin límite)"); ax.set_ylabel("F1 macro")
    ax.set_title("Efecto de la profundidad: subajuste vs. sobreajuste")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "curva_profundidad.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(arbol_legible.named_steps["arbol"],
              feature_names=list(arbol_legible.named_steps["prep"].get_feature_names_out()),
              class_names=list(arbol_legible.named_steps["arbol"].classes_),
              filled=True, rounded=True, impurity=False, proportion=True, fontsize=8, ax=ax)
    ax.set_title("Árbol de decisión legible (profundidad 3)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "arbol_profundidad3.png"), dpi=150); plt.close(fig)


def validacion_temporal(verbose=True):
    """Prueba más exigente: entrena con las 3 primeras semanas y evalúa con la
    cuarta (días que el modelo nunca vio, como pasaría en operación real)."""
    df = cargar_datos()
    corte = sorted(df["fecha"].unique())[21]          # primer día de la semana 4
    tr, te = df[df["fecha"] < corte], df[df["fecha"] >= corte]
    X_tr, y_tr = matriz_x_y(tr)
    X_te, y_te = matriz_x_y(te)
    modelo = modelo_arbol(max_depth=None, min_samples_leaf=20).fit(X_tr, y_tr)
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    res = {"corte": corte, "n_entrenamiento": int(len(tr)), "n_prueba": int(len(te)),
           "arbol": evaluar("Árbol de decisión", modelo, X_te, y_te),
           "linea_base": evaluar("Línea base", base, X_te, y_te)}
    if verbose:
        print(f"Validación temporal: entrenamiento antes de {corte} ({len(tr)} registros), "
              f"prueba desde {corte} ({len(te)} registros)")
        print(pd.DataFrame([res["linea_base"], res["arbol"]]).to_string(index=False))
    return res


if __name__ == "__main__":
    if "--temporal" in sys.argv:
        validacion_temporal()
    else:
        entrenar_y_evaluar()
    sys.exit(0)
