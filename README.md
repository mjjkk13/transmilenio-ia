# Sistema inteligente de rutas para TransMilenio (Bogotá)

Inteligencia Artificial, Ingeniería en Ciencia de Datos, Corporación Universitaria Iberoamericana.

El mismo problema (moverse por la red troncal de TransMilenio) se trabaja en tres actividades del curso:

| Actividad | Tema | Carpeta principal | Documentos |
|---|---|---|---|
| 2 | Reglas lógicas + búsqueda A\* | `sistema/`, `main.py` | `docs/Documento_de_pruebas.pdf` |
| 3 | Aprendizaje **supervisado**: árbol de decisión que predice la congestión de cada estación | `actividad3_supervisado/` | `docs/actividad3/` |
| 4 | Aprendizaje **no supervisado**: agrupamiento de estaciones por perfil horario de demanda | `actividad4_no_supervisado/` | `docs/actividad4/` |

Los datos de las actividades 3 y 4 están en `datos/` (ver la sección [Datos](#datos-actividades-3-y-4)).

---

# Actividad 2 — Sistema basado en reglas y búsqueda

Sistema basado en conocimiento que, a partir de una **base de conocimiento escrita en reglas lógicas**, encuentra la **mejor ruta** (menor tiempo estimado) entre dos estaciones del sistema de transporte masivo de Bogotá. Combina:

1. **Representación del conocimiento** con hechos y reglas (cláusulas de Horn) — capítulo 2.
2. **Sistema basado en reglas** con un motor de inferencia por **encadenamiento hacia adelante**, negación por fallo estratificada y trazabilidad de las reglas usadas — capítulo 3.
3. **Búsqueda heurística A\*** con heurística admisible, comparada con costo uniforme (Dijkstra), búsqueda voraz y búsqueda en amplitud — capítulo 9.

## Requisitos

- Python 3.8 o superior.
- La Actividad 2 no usa librerías externas (solo la biblioteca estándar).
- Las actividades 3 y 4 necesitan las librerías de `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Estructura

```
transmilenio-ia/
├── main.py                       # interfaz de línea de comandos
├── sistema/
│   ├── motor_inferencia.py       # unificación, reglas y encadenamiento hacia adelante
│   ├── base_conocimiento.py      # hechos (estaciones, tramos) y reglas R1–R8
│   └── busqueda.py               # A*, costo uniforme, voraz y amplitud
├── tests/test_sistema.py         # 18 pruebas unitarias (Act. 2)
├── docs/salidas/                 # salidas reales de los casos de prueba (Act. 2)
│
├── datos/                        # Act. 3 y 4: generador y archivos CSV
├── actividad3_supervisado/       # árbol de decisión + integración con las rutas
├── actividad4_no_supervisado/    # K-medias y agrupamiento jerárquico
├── tests/test_actividad3.py      # 17 pruebas
├── tests/test_actividad4.py      # 15 pruebas
└── docs/actividad3/, docs/actividad4/   # descripción de datos, pruebas y salidas
```

## Ejecución

```bash
git clone <URL-del-repositorio>
cd transmilenio-ia

# Mejor ruta con A* (algoritmo por defecto)
python main.py --origen "Portal Norte" --destino "Portal Américas"

# Comparar los cuatro algoritmos de búsqueda
python main.py -o "Portal Suba" -d "Universidades" --comparar

# Ruta con una estación cerrada y explicación de las reglas aplicadas
python main.py -o "Portal Norte" -d "Portal Américas" --cerrar "Av. Jiménez" --explicar

# Estaciones congestionadas (añaden demora)
python main.py -o "Portal Eldorado" -d "Tercer Milenio" --congestion "Av. El Dorado"

# Ver estaciones por troncal y la base de reglas
python main.py --listar
python main.py -o "Héroes" -d "Calle 72" --reglas

# Modo interactivo (pide origen y destino)
python main.py
```

En Windows se usa `python`; en Linux/macOS puede ser `python3`. Los nombres de estación aceptan minúsculas y sin tildes (`"portal americas"`), y si hay un error de escritura el sistema sugiere estaciones parecidas.

| Opción | Descripción |
|---|---|
| `-o`, `--origen` | estación de origen |
| `-d`, `--destino` | estación de destino |
| `-a`, `--algoritmo` | `astar` (defecto), `ucs`, `voraz`, `bfs` |
| `--comparar` | ejecuta los cuatro algoritmos y muestra un resumen |
| `--cerrar EST` | marca una estación como cerrada (repetible) |
| `--congestion EST` | marca una estación como congestionada, +4 min (repetible) |
| `--transbordo MIN` | penalización por transbordo en minutos (defecto 4) |
| `--explicar` | muestra la cadena de reglas que justifica cada tramo de la ruta |
| `--listar` | lista las estaciones por troncal |
| `--reglas` | imprime la base de reglas |

Códigos de salida: `0` ruta encontrada, `1` error de entrada, `2` no existe ruta transitable.

## Pruebas

```bash
python -m unittest discover -s tests -v
```

Las pruebas verifican el motor de inferencia (unificación, reglas recursivas, negación por fallo), las reglas de la base (simetría, transferencias, cierres), que A\* obtiene el mismo costo óptimo que Dijkstra expandiendo menos nodos, que la heurística es admisible en los 4 422 pares de estaciones y consistente, y los casos límite (origen = destino, estación cerrada, ruta inexistente, nombres mal escritos).

## Base de conocimiento

**Hechos iniciales:** `estacion(N, lat, lon)`, `portal(N)`, `tramo(A, B, troncal, minutos)`, `enlace_peatonal(A, B, minutos)`, `parametro(nombre, valor)` y, según la consulta, `cerrada(N)` y `congestionada(N)`.

**Reglas:**

| Regla | Forma lógica |
|---|---|
| R1 | tramo(a,b,t,m) → conexion(a,b,t,m) |
| R2 | tramo(a,b,t,m) → conexion(b,a,t,m) |
| R3 | enlace_peatonal(a,b,m) → conexion(a,b,Caminata,m) |
| R4 | enlace_peatonal(a,b,m) → conexion(b,a,Caminata,m) |
| R5 | conexion(a,b,t,m) ∧ t ≠ Caminata → sirve(t,a) |
| R6 | sirve(t1,x) ∧ sirve(t2,x) ∧ t1 ≠ t2 → transferencia(x,t1,t2) |
| R7 | congestionada(x) ∧ parametro(demora_congestion,d) → demora(x,d) |
| R8 | conexion(a,b,t,m) ∧ ¬cerrada(a) ∧ ¬cerrada(b) → transitable(a,b,t,m) |

La búsqueda solo usa los hechos `transitable/4` y `demora/2` deducidos por el motor.

**Heurística de A\*:** h(n) = distancia en línea recta (haversine) de n al destino / 26 km/h. Es admisible porque cada tramo cuesta al menos distancia recta × 1,2 / 26 km/h + 0,5 min de parada.

## Supuestos y limitaciones

- La red es **simplificada**: 67 estaciones reales de 11 troncales/ramales, no todas las del sistema.
- Las **coordenadas son aproximadas** y los tiempos se **estiman** con ellas (velocidad comercial 26 km/h, factor de recorrido 1,2, 0,5 min por parada, caminata a 4,5 km/h). No son datos oficiales de TransMilenio S.A.
- Cambiar de troncal se modela como transbordo, aunque en la operación real algunas rutas recorren varias troncales sin cambiar de bus. No se modelan rutas fáciles/expresas ni horarios.
- Para trabajar con datos oficiales se puede reemplazar el diccionario `ESTACIONES` con la capa *Estaciones Troncales de TRANSMILENIO* del portal de datos abiertos de Bogotá (licencia CC BY 4.0).

---

# Datos (actividades 3 y 4)

No existe una fuente abierta que traiga a la vez la demanda por estación y hora, una etiqueta de congestión y variables de contexto (lluvia, eventos). Por eso se generó una **muestra sintética** sobre las 67 estaciones de la red de la Actividad 2, con la misma estructura que los conjuntos abiertos de TransMilenio (*Consolidado de salidas sistema troncal por franja horaria*, Datos Abiertos Bogotá). **No son datos oficiales.** La descripción completa está en `docs/actividad3/Descripcion_de_los_datos.pdf` y `docs/actividad4/Descripcion_de_los_datos.pdf`.

| Archivo | Filas | Uso |
|---|---|---|
| `datos/estaciones_atributos.csv` | 67 | atributos fijos de cada estación (tipo, zona, uso del suelo, capacidad) |
| `datos/observaciones_congestion.csv` | 33 768 | estación × día × hora (4 semanas de marzo de 2026, 5:00–22:00) — Actividad 3 |
| `datos/perfiles_demanda_estaciones.csv` | 67 | entradas y salidas promedio de un día hábil por hora — Actividad 4 |

```bash
python datos/generar_datos.py      # vuelve a generar los tres CSV (semilla fija 2026)
```

# Actividad 3 — Aprendizaje supervisado

**Problema:** predecir el nivel de congestión (`bajo`, `medio`, `alto`) de una estación en una hora, con información que se conoce de antemano (estación, hora, tipo de día, lluvia, evento), y usar esa predicción en el planificador de rutas.

```bash
# entrena línea base, árbol de decisión (profundidad elegida con validación cruzada),
# regresión logística y bosque aleatorio; guarda métricas y gráficas en actividad3_supervisado/resultados/
python actividad3_supervisado/modelo_congestion.py

# validación temporal: entrena con 3 semanas y prueba con la cuarta
python actividad3_supervisado/modelo_congestion.py --temporal

# predice la congestión de toda la red y recalcula la ruta A* de la Actividad 2
python actividad3_supervisado/predecir_y_rutear.py -o "Portal Usme" -d "CAN" --hora 18
python actividad3_supervisado/predecir_y_rutear.py -o "Portal Suba" -d "Universidades" --hora 17 --lluvia
python actividad3_supervisado/predecir_y_rutear.py -o "Portal Suba" -d "Campín" --hora 19 --dia sabado --evento
```

Resultado principal (conjunto de prueba, 6 754 registros): el árbol de decisión obtiene **F1 macro 0,796** y detecta el **92 %** de las horas con congestión alta, frente a F1 macro 0,287 de la línea base. Las reglas del árbol de profundidad 3 están en `resultados/reglas_arbol_profundidad3.txt`.

# Actividad 4 — Aprendizaje no supervisado

**Problema:** sin usar etiquetas, descubrir qué tipos de estación hay en la red según la hora en que la gente entra y sale.

```bash
python actividad4_no_supervisado/agrupamiento_estaciones.py          # k elegido por silueta (k = 3)
python actividad4_no_supervisado/agrupamiento_estaciones.py --k 4    # resultados en resultados/k4/
```

Usa K-medias (k = 2 a 8, método del codo y silueta) y agrupamiento jerárquico aglomerativo de Ward, con PCA para visualizar. Con k = 3 (silueta 0,606) aparecen estaciones de **origen residencial**, de **destino laboral** y de **destino mixto**; con k = 4 el grupo mixto se separa en **universidades** y **comercio**.

# Pruebas de todo el repositorio

```bash
python -m unittest discover -s tests -v     # 50 pruebas: 18 (Act. 2) + 17 (Act. 3) + 15 (Act. 4)
```

## Autora

Mariana Jiménez Villa (trabajo individual).
