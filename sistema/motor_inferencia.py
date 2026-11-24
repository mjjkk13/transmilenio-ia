"""
Motor de inferencia por encadenamiento hacia adelante (forward chaining).

Representación:
  - Un HECHO es una tupla:          ("conexion", "Calle 100", "Calle 85", "B", 2.1)
  - Una VARIABLE es un str con "?":  "?a", "?troncal"
  - Una REGLA es una cláusula de Horn:  cuerpo (lista de literales) -> cabeza

Literales especiales del cuerpo:
  ("no", literal)        negación por fallo (la regla se dispara si el literal NO es deducible)
  ("distinto", x, y)     predicado predefinido: x != y

Las reglas se agrupan en ESTRATOS. Cada estrato se ejecuta hasta el punto fijo
(cuando ninguna regla genera hechos nuevos) antes de pasar al siguiente. Así la
negación por fallo solo consulta hechos que ya no pueden cambiar
(negación estratificada).
"""

from dataclasses import dataclass, field


def es_variable(termino):
    return isinstance(termino, str) and termino.startswith("?")


def sustituir(literal, ligaduras):
    """Reemplaza las variables del literal por sus valores ligados."""
    return tuple(ligaduras.get(t, t) if es_variable(t) else t for t in literal)


def unificar(patron, hecho, ligaduras):
    """Unifica un patrón (con variables) con un hecho concreto.
    Devuelve las ligaduras extendidas o None si no unifican."""
    if len(patron) != len(hecho):
        return None
    nuevas = dict(ligaduras)
    for p, h in zip(patron, hecho):
        if es_variable(p):
            if p in nuevas:
                if nuevas[p] != h:
                    return None
            else:
                nuevas[p] = h
        elif p != h:
            return None
    return nuevas


@dataclass
class Regla:
    nombre: str
    cuerpo: list
    cabeza: tuple
    descripcion: str = ""
    estrato: int = 0

    def __str__(self):
        def fmt(lit):
            if lit[0] == "no":
                return "¬" + fmt(lit[1])
            return f"{lit[0]}({', '.join(str(a) for a in lit[1:])})"
        return f"{self.nombre}: {' ∧ '.join(fmt(l) for l in self.cuerpo)} → {fmt(self.cabeza)}"


@dataclass
class BaseConocimiento:
    hechos: set = field(default_factory=set)
    reglas: list = field(default_factory=list)
    # justificación de cada hecho deducido: hecho -> (regla, [hechos usados])
    justificacion: dict = field(default_factory=dict)
    # índice por predicado para acelerar la búsqueda de hechos
    _indice: dict = field(default_factory=dict)

    # ---------------- gestión de hechos ----------------
    def afirmar(self, hecho):
        hecho = tuple(hecho)
        if hecho in self.hechos:
            return False
        self.hechos.add(hecho)
        self._indice.setdefault(hecho[0], set()).add(hecho)
        return True

    def agregar_regla(self, regla):
        self.reglas.append(regla)

    def consultar(self, patron):
        """Devuelve la lista de ligaduras que satisfacen el patrón.
        Ej.: consultar(("conexion", "Héroes", "?b", "?t", "?m"))"""
        resultados = []
        for hecho in self._indice.get(patron[0], ()):
            lig = unificar(patron, hecho, {})
            if lig is not None:
                resultados.append(lig)
        return resultados

    def existe(self, hecho):
        return tuple(hecho) in self.hechos

    # ---------------- inferencia ----------------
    def _satisfacer(self, cuerpo, ligaduras, usados):
        """Generador de (ligaduras, hechos_usados) que satisfacen todo el cuerpo."""
        if not cuerpo:
            yield ligaduras, usados
            return
        literal, resto = cuerpo[0], cuerpo[1:]

        if literal[0] == "no":
            concreto = sustituir(literal[1], ligaduras)
            if not any(True for _ in self._coincidencias(concreto, ligaduras)):
                yield from self._satisfacer(resto, ligaduras, usados)
            return

        if literal[0] == "distinto":
            a, b = sustituir(literal[1:], ligaduras)
            if a != b:
                yield from self._satisfacer(resto, ligaduras, usados)
            return

        for nuevas, hecho in self._coincidencias(literal, ligaduras):
            yield from self._satisfacer(resto, nuevas, usados + [hecho])

    def _coincidencias(self, literal, ligaduras):
        patron = sustituir(literal, ligaduras)
        for hecho in self._indice.get(patron[0], ()):
            nuevas = unificar(patron, hecho, ligaduras)
            if nuevas is not None:
                yield nuevas, hecho

    def inferir(self, traza=None):
        """Encadenamiento hacia adelante por estratos hasta el punto fijo.
        Devuelve el número de hechos nuevos deducidos."""
        total = 0
        for estrato in sorted({r.estrato for r in self.reglas}):
            reglas = [r for r in self.reglas if r.estrato == estrato]
            ciclo = 0
            while True:
                ciclo += 1
                nuevos = []
                for regla in reglas:
                    for lig, usados in self._satisfacer(regla.cuerpo, {}, []):
                        hecho = sustituir(regla.cabeza, lig)
                        if hecho not in self.hechos:
                            nuevos.append((hecho, regla, usados))
                agregados = 0
                for hecho, regla, usados in nuevos:
                    if self.afirmar(hecho):
                        self.justificacion[hecho] = (regla, usados)
                        agregados += 1
                if traza is not None:
                    traza.append(f"Estrato {estrato}, ciclo {ciclo}: {agregados} hechos nuevos")
                total += agregados
                if agregados == 0:
                    break
        return total

    def explicar(self, hecho, nivel=0, max_nivel=3):
        """Devuelve las líneas que explican cómo se dedujo un hecho."""
        hecho = tuple(hecho)
        sangria = "   " * nivel
        texto = f"{hecho[0]}({', '.join(str(a) for a in hecho[1:])})"
        if hecho not in self.justificacion:
            return [f"{sangria}• {texto}  [hecho de la base]"]
        regla, usados = self.justificacion[hecho]
        lineas = [f"{sangria}• {texto}  [deducido por {regla.nombre}: {regla.descripcion}]"]
        if nivel < max_nivel:
            for u in usados:
                lineas.extend(self.explicar(u, nivel + 1, max_nivel))
        return lineas
