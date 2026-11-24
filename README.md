# Sistema inteligente de rutas para TransMilenio (Bogotá)

Actividad 2 — Inteligencia Artificial, Ingeniería en Ciencia de Datos, Corporación Universitaria Iberoamericana.

Sistema basado en conocimiento que, a partir de una **base de conocimiento escrita en reglas lógicas**, encuentra la **mejor ruta** (menor tiempo estimado) entre dos estaciones del sistema de transporte masivo de Bogotá. Combina:

1. **Representación del conocimiento** con hechos y reglas (cláusulas de Horn) — capítulo 2.
2. **Sistema basado en reglas** con un motor de inferencia por **encadenamiento hacia adelante**, negación por fallo estratificada y trazabilidad de las reglas usadas — capítulo 3.
3. **Búsqueda heurística A\*** con heurística admisible, comparada con costo uniforme (Dijkstra), búsqueda voraz y búsqueda en amplitud — capítulo 9.

## Requisitos

- Python 3.8 o superior.
- No usa librerías externas (solo la biblioteca estándar), así que no hay que instalar nada.

## Estructura

```
transmilenio-ia/
├── main.py                       # interfaz de línea de comandos
├── sistema/
│   ├── motor_inferencia.py       # unificación, reglas y encadenamiento hacia adelante
│   ├── base_conocimiento.py      # hechos (estaciones, tramos) y reglas R1–R8
│   └── busqueda.py               # A*, costo uniforme, voraz y amplitud
├── tests/test_sistema.py         # 18 pruebas unitarias
└── docs/salidas/                 # salidas reales de los casos de prueba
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

## Autora

Mariana Jiménez Villa (trabajo individual).
