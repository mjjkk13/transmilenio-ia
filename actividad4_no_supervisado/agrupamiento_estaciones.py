"""
Actividad 4 — Aprendizaje NO SUPERVISADO.
Agrupamiento de las 67 estaciones de la red según su PERFIL HORARIO de demanda
(entradas y salidas de un día hábil promedio), sin usar ninguna etiqueta.

Pregunta: ¿qué tipos de estación hay en la red según la hora a la que la gente
entra y sale? Sirve para planear la flota por franja y para darle al sistema de
rutas (Act. 2) y al modelo supervisado (Act. 3) una variable "tipo de estación"
aprendida de los datos.

Pasos:
  1. Características: proporción de las entradas del día en cada hora (18 columnas),
     proporción de las salidas en cada hora (18) y log10 del volumen diario.
     Se usan proporciones para comparar la FORMA del perfil, no solo el tamaño.
  2. Estandarización (media 0, desviación 1).
  3. K-medias para k = 2..8: método del codo (inercia) y coeficiente de silueta.
  4. Agrupamiento jerárquico aglomerativo (enlace de Ward) y dendrograma.
  5. Comparación entre ambos métodos (índice de Rand ajustado, ARI).
  6. Interpretación de cada grupo con su perfil promedio y PCA en 2D.
  7. Validación externa: el uso del suelo (que NO se usó para agrupar) se compara
     con los grupos encontrados.

Uso:
  python actividad4_no_supervisado/agrupamiento_estaciones.py
  python actividad4_no_supervisado/agrupamiento_estaciones.py --k 4
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from sklearn.cluster import AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
DATOS = os.path.join(RAIZ, "datos")
RESULTADOS = os.path.join(AQUI, "resultados")
SEMILLA = 42
HORAS = list(range(5, 23))
RANGO_K = range(2, 9)


def cargar_datos():
    perf = pd.read_csv(os.path.join(DATOS, "perfiles_demanda_estaciones.csv"))
    est = pd.read_csv(os.path.join(DATOS, "estaciones_atributos.csv"))
    return perf.merge(est, on="estacion", how="left", validate="one_to_one")


def caracteristicas(df):
    ent = df[[f"ent_h{h:02d}" for h in HORAS]].to_numpy(dtype=float)
    sal = df[[f"sal_h{h:02d}" for h in HORAS]].to_numpy(dtype=float)
    if (ent < 0).any() or (sal < 0).any():
        raise ValueError("Hay conteos negativos")
    p_ent = ent / ent.sum(axis=1, keepdims=True)
    p_sal = sal / sal.sum(axis=1, keepdims=True)
    volumen = np.log10(ent.sum(axis=1) + sal.sum(axis=1)).reshape(-1, 1)
    X = np.hstack([p_ent, p_sal, volumen])
    nombres = [f"p_ent_h{h:02d}" for h in HORAS] + [f"p_sal_h{h:02d}" for h in HORAS] + ["log10_volumen"]
    return pd.DataFrame(X, columns=nombres, index=df["estacion"])


def explorar_k(Xs):
    filas = []
    for k in RANGO_K:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA).fit(Xs)
        filas.append({"k": k, "inercia": round(km.inertia_, 2),
                      "silueta": round(silhouette_score(Xs, km.labels_), 4)})
    return pd.DataFrame(filas)


NOMBRES_DESTINO = ["Destino laboral (oficinas)", "Destino de estudio (universidades)",
                   "Comercial / uso mixto"]


def nombrar_grupos(perfiles):
    """Pone nombres interpretables a los grupos (solo para leer los resultados;
    el agrupamiento ya se hizo sin ninguna etiqueta).

    perfiles: {grupo: (perfil_entradas, perfil_salidas)}
      * Origen residencial: la gente ENTRA en la mañana y SALE en la tarde.
      * Los demás grupos se ordenan por la concentración del pico de salidas en la
        mañana: el más concentrado es el de oficinas, luego estudio y luego el
        comercial, cuyo perfil es más plano durante el día.
    """
    nombres, destino = {}, []
    for g, (pe, ps) in perfiles.items():
        pico_e, pico_s = HORAS[int(np.argmax(pe))], HORAS[int(np.argmax(ps))]
        if pico_e <= 9 and pico_s >= 16:
            nombres[g] = "Origen residencial"
        else:
            destino.append((float(ps.max()), g))
    destino.sort(reverse=True)
    if len(destino) == 1:
        lista = ["Destino (uso mixto)"]
    elif len(destino) == 2:
        lista = ["Destino laboral (oficinas)", "Destino mixto (comercio y estudio)"]
    else:
        lista = NOMBRES_DESTINO + [f"Uso mixto {i}" for i in range(2, len(destino))]
    for i, (_, g) in enumerate(destino):
        nombres[g] = lista[i]
    # si hay varios grupos residenciales se numeran
    res = [g for g, n in nombres.items() if n == "Origen residencial"]
    if len(res) > 1:
        for i, g in enumerate(sorted(res), 1):
            nombres[g] = f"Origen residencial {i}"
    return nombres


def agrupar(k=None, guardar=True, verbose=True, carpeta=None):
    """Si se fija k, los resultados se guardan en resultados/k<k>/ para no pisar
    los del k elegido automáticamente."""
    global RESULTADOS
    RESULTADOS = carpeta or (os.path.join(AQUI, "resultados") if k is None
                             else os.path.join(AQUI, "resultados", f"k{k}"))
    df = cargar_datos()
    X = caracteristicas(df)
    Xs = StandardScaler().fit_transform(X)

    tabla_k = explorar_k(Xs)
    k_elegido = int(tabla_k.loc[tabla_k["silueta"].idxmax(), "k"]) if k is None else int(k)

    km = KMeans(n_clusters=k_elegido, n_init=20, random_state=SEMILLA).fit(Xs)
    ward = AgglomerativeClustering(n_clusters=k_elegido, linkage="ward").fit(Xs)
    df["grupo_kmeans"] = km.labels_
    df["grupo_jerarquico"] = ward.labels_
    df["silueta_individual"] = np.round(silhouette_samples(Xs, km.labels_), 4)

    # Perfiles promedio y nombre de cada grupo
    p_ent = X[[c for c in X.columns if c.startswith("p_ent")]].to_numpy()
    p_sal = X[[c for c in X.columns if c.startswith("p_sal")]].to_numpy()
    perfiles = {g: (p_ent[km.labels_ == g].mean(0), p_sal[km.labels_ == g].mean(0))
                for g in range(k_elegido)}
    nombre_de = nombrar_grupos(perfiles)
    grupos = []
    for g in range(k_elegido):
        m = km.labels_ == g
        pe, ps = (HORAS[int(np.argmax(v))] for v in perfiles[g])
        sub = df[m]
        grupos.append({
            "grupo": g, "nombre": nombre_de[g], "n_estaciones": int(m.sum()),
            "pico_entradas": f"{pe}:00", "pico_salidas": f"{ps}:00",
            "entradas_dia_promedio": int(round(sub["entradas_dia"].mean())),
            "portales": int(sub["es_portal"].sum()),
            "silueta_media": round(float(sub["silueta_individual"].mean()), 4),
            "estaciones": list(sub["estacion"]),
        })
    df["tipo_aprendido"] = df["grupo_kmeans"].map(nombre_de)

    ari_metodos = adjusted_rand_score(km.labels_, ward.labels_)
    ari_uso = adjusted_rand_score(df["uso_suelo"], km.labels_)
    tabla_uso = pd.crosstab(df["tipo_aprendido"], df["uso_suelo"])

    pca = PCA(n_components=2, random_state=SEMILLA).fit(Xs)
    coords = pca.transform(Xs)

    resultado = {
        "n_estaciones": int(len(df)), "n_caracteristicas": int(X.shape[1]),
        "exploracion_k": tabla_k.to_dict(orient="records"),
        "k_elegido": k_elegido,
        "silueta_kmeans": round(float(silhouette_score(Xs, km.labels_)), 4),
        "silueta_jerarquico": round(float(silhouette_score(Xs, ward.labels_)), 4),
        "ari_kmeans_vs_jerarquico": round(float(ari_metodos), 4),
        "ari_kmeans_vs_uso_suelo": round(float(ari_uso), 4),
        "varianza_explicada_pca2": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "grupos": grupos,
        "tabla_grupo_vs_uso_suelo": {str(i): {str(c): int(v) for c, v in r.items()}
                                     for i, r in tabla_uso.iterrows()},
    }

    if guardar:
        os.makedirs(RESULTADOS, exist_ok=True)
        with open(os.path.join(RESULTADOS, "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(resultado, f, ensure_ascii=False, indent=2)
        df[["estacion", "troncal_principal", "tipo_estacion", "uso_suelo", "grupo_kmeans",
            "grupo_jerarquico", "tipo_aprendido", "silueta_individual"]].to_csv(
            os.path.join(RESULTADOS, "estaciones_agrupadas.csv"), index=False, encoding="utf-8")
        _graficas(df, Xs, tabla_k, k_elegido, p_ent, p_sal, km.labels_, nombre_de, coords, pca)

    if verbose:
        print(f"Estaciones: {len(df)} | características: {X.shape[1]}")
        print("\nExploración del número de grupos (K-medias):")
        print(tabla_k.to_string(index=False))
        print(f"\nk elegido = {k_elegido}  (máxima silueta)" if k is None else f"\nk fijado = {k_elegido}")
        print(f"Silueta K-medias = {resultado['silueta_kmeans']} | Silueta jerárquico (Ward) = "
              f"{resultado['silueta_jerarquico']}")
        print(f"ARI K-medias vs jerárquico = {resultado['ari_kmeans_vs_jerarquico']}")
        for gr in grupos:
            print(f"\nGrupo {gr['grupo']}: {gr['nombre']}  ({gr['n_estaciones']} estaciones, "
                  f"pico entradas {gr['pico_entradas']}, pico salidas {gr['pico_salidas']}, "
                  f"{gr['entradas_dia_promedio']} entradas/día en promedio)")
            print("   " + ", ".join(gr["estaciones"]))
        print("\nValidación externa — grupo aprendido vs. uso del suelo (no usado para agrupar):")
        print(tabla_uso.to_string())
        print(f"ARI grupos vs uso del suelo = {resultado['ari_kmeans_vs_uso_suelo']}")
    return resultado, df


def _graficas(df, Xs, tabla_k, k, p_ent, p_sal, etiquetas, nombre_de, coords, pca):
    colores = plt.cm.tab10.colors

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(tabla_k["k"], tabla_k["inercia"], "o-", color="#2b6cb0", label="Inercia (codo)")
    ax1.set_xlabel("Número de grupos k"); ax1.set_ylabel("Inercia (suma de distancias²)", color="#2b6cb0")
    ax2 = ax1.twinx()
    ax2.plot(tabla_k["k"], tabla_k["silueta"], "s--", color="#c05621", label="Silueta")
    ax2.set_ylabel("Coeficiente de silueta", color="#c05621")
    ax1.axvline(k, color="grey", ls=":", lw=1)
    ax1.set_title("Elección de k: método del codo y silueta")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "eleccion_k.png"), dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for g in range(k):
        m = etiquetas == g
        axes[0].plot(HORAS, p_ent[m].mean(0) * 100, "o-", color=colores[g], label=nombre_de[g])
        axes[1].plot(HORAS, p_sal[m].mean(0) * 100, "o-", color=colores[g], label=nombre_de[g])
    for ax, t in zip(axes, ("Entradas", "Salidas")):
        ax.set_title(f"{t}: % del día en cada hora (promedio del grupo)")
        ax.set_xlabel("Hora"); ax.set_xticks(HORAS[::2]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("% del total diario")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "perfiles_por_grupo.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for g in range(k):
        m = etiquetas == g
        ax.scatter(coords[m, 0], coords[m, 1], color=colores[g], label=nombre_de[g], s=40, edgecolor="k", lw=0.4)
    for i, n in enumerate(df["estacion"]):
        if df["es_portal"].iloc[i]:
            ax.annotate(n, coords[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
    v = pca.explained_variance_ratio_
    ax.set_xlabel(f"Componente principal 1 ({v[0]:.0%} de la varianza)")
    ax.set_ylabel(f"Componente principal 2 ({v[1]:.0%})")
    ax.set_title("Estaciones proyectadas con PCA, coloreadas por grupo")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "pca_grupos.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 7))
    for g in range(k):
        m = etiquetas == g
        ax.scatter(df.loc[m, "longitud"], df.loc[m, "latitud"], color=colores[g], label=nombre_de[g],
                   s=45, edgecolor="k", lw=0.4)
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud"); ax.set_aspect("equal")
    ax.set_title("Ubicación de las estaciones por grupo")
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "mapa_grupos.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    Z = linkage(Xs, method="ward")
    dendrogram(Z, labels=list(df["estacion"]), leaf_rotation=90, leaf_font_size=6,
               color_threshold=Z[-(k - 1), 2], ax=ax)
    ax.set_ylabel("Distancia (Ward)")
    ax.set_title(f"Dendrograma — agrupamiento jerárquico aglomerativo (corte en {k} grupos)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTADOS, "dendrograma.png"), dpi=160); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Agrupamiento de estaciones por perfil de demanda")
    ap.add_argument("--k", type=int, default=None, help="número de grupos (por defecto: máxima silueta)")
    a = ap.parse_args()
    agrupar(k=a.k)
    sys.exit(0)
