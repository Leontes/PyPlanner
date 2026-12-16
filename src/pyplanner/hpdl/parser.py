"""Fase 1 del parser de HPDL: HPDL → documento JSON.

Como la de PDDL (:mod:`pyplanner.pddl.parser`), de la que hereda, esta fase solo comprueba la
**sintaxis** y genera un documento JSON que conserva la estructura del HPDL. Lee toda la
sintaxis del manual de HTN-PDDL 1.1, también lo que el planificador todavía no usa; la fase 2
decide qué admite. El documento lleva ``"language": "hpdl"``.

Lo que añade a PDDL:

* **Tareas compuestas** (``:task``), con sus métodos dentro (``:method``), y sus redes de tareas
  en árbol: secuencias ``( )``, bloques sin orden ``[ ]``, permutaciones ``< >``, tareas
  inmediatas (``! t``), inlines (``(:inline φ ε)``, ``(:!inline φ ε)``) y ``(:achieve φ)``,
  con restricciones de tiempo al principio de cada bloque (``(= ?start 10)``…). La lista de
  métodos puede ir en un corte (``(! …)``), en orden aleatorio (``(:random …)``) o las dos.
* **En las fórmulas:** el corte ``(! φ)``, ``(:sortby ?v :asc φ)``, ``(bind ?v <expresión>)``,
  ``(:print …)``, la desigualdad ``!=`` y las variables con tipo dentro de un literal
  (``(en ?y - pieza)``), que restringen la ligadura al tipo.
* **En los efectos:** ``(:maintain <átomo>)`` y ``(not (:maintain <átomo>))``.
* **En las expresiones:** ``:abs``, ``:sqrt``, ``:pow`` y variables (las que liga ``bind``).
* **Tiempo:** las condiciones ``(between <instante> and <instante> φ)`` y ``(at <expresión> φ)``
  y los efectos ``(at <expresión> ε)`` de las acciones durativas (una condición sin momento
  vale al empezar); en el estado inicial, ``(between a and b [and every n] <átomo>)`` y fechas
  entre comillas; la sección ``:customization``.
* **Código Python** en las funciones y los derivados (``{ … }``) y la sección ``:PyInit``.
* **Procesos y eventos**, con la sintaxis de PDDL+ (``:process``, ``:event`` y ``#t`` en los
  efectos continuos de los procesos y de las acciones durativas). Son del mundo, no tareas: no
  van en las redes.
* **Metadatos:** ``:meta ((:tag <nombre> "<texto>") …)`` en acciones, tareas, métodos y la red
  objetivo.
* **El problema** tiene una red objetivo (``:tasks-goal``) y, opcionalmente, un objetivo de
  estado (``:goal``) que se comprueba al acabar.

**Nombres.** Admiten letras de cualquier alfabeto (``Peña``), y se identifican con las letras
ASCII en minúsculas, como en SIADEX. El documento guarda en ``spelling`` la grafía declarada de
cada nombre que no la tenga en minúsculas, para escribir los planes con ella.

Los requisitos son los de HPDL (:data:`HPDL_REQUIREMENTS`). El modo estricto (que cada
construcción tenga su requisito) lo comprueba la fase 2.
"""

import re
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from pyplanner.errors import PDDLSyntaxError
from pyplanner.hpdl.requirements import HPDL_REQUIREMENTS
from pyplanner.hpdl.sexpr import Bracket, Code, Name, Text, parse_sexprs
from pyplanner.pddl.parser import JSONDict, _Parser
from pyplanner.pddl.sexpr import SExpr, SList, Symbol
from pyplanner.schema import SCHEMA_VERSION

#: Versión del formato JSON de los documentos HPDL (la 8 introdujo HPDL).
HPDL_SCHEMA_VERSION = SCHEMA_VERSION


_HPDL_NAME = re.compile(r"^[^\W\d_][\w-]*$")
_HPDL_VARIABLE = re.compile(r"^\?[^\W\d_][\w-]*$")
_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")

#: Secciones del dominio que pueden repetirse.
_REPEATED = (":action", ":durative-action", ":derived", ":task", ":process", ":event")
#: Comparadores de las restricciones de tiempo de una red, y sus variables.
_TIME_COMPARATORS = frozenset({"=", "<", ">", "<=", ">="})
_TIME_VARIABLES = {"?start": "start", "?end": "end", "?duration": "duration"}
#: Desigualdades de HPDL.
_INEQUALITIES = frozenset({"!=", "<>"})
#: Operadores de expresión de HPDL con su número de argumentos.
_HPDL_OPERATORS = {":abs": 1, ":sqrt": 1, ":pow": 2}
#: Claves de :customization (con el nombre en el JSON) y unidades de tiempo.
_CUSTOMIZATION = {
    ":time-unit": "time_unit",
    ":time-format": "time_format",
    ":time-start": "time_start",
    ":time-horizon-limit": "time_horizon_limit",
    ":time-horizon-relative": "time_horizon_relative",
}
_TIME_UNITS = frozenset({":years", ":months", ":days", ":hours", ":minutes", ":seconds"})
#: Hojas de una red que no son tareas.
_LEAVES = frozenset({":inline", ":!inline", ":achieve"})


def parse_hpdl(text: str, filename: str | None = None, *, locations: bool = True) -> JSONDict:
    """Convierte un dominio o un problema HPDL en su documento JSON.

    Raises:
        PDDLSyntaxError: si el texto no es HPDL bien formado.
    """
    return _HPDLParser(filename, locations).parse(text)


def parse_hpdl_file(path: str | Path, *, locations: bool = True) -> JSONDict:
    """Lee y convierte un fichero HPDL. Se lee en UTF-8; si no lo es, en Latin-1 (SIADEX)."""
    path = Path(path)
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return parse_hpdl(text, str(path), locations=locations)


class _HPDLParser(_Parser):
    """El parser de PDDL ampliado con HPDL."""

    _name_re = _HPDL_NAME
    _variable_re = _HPDL_VARIABLE

    def __init__(self, filename: str | None, locations: bool) -> None:
        super().__init__(filename, locations)
        #: Grafía declarada de los nombres que no la tienen en minúsculas.
        self.spelling: dict[str, str] = {}

    # --- Entrada -----------------------------------------------------------------------

    def parse(self, text: str) -> JSONDict:
        exprs = parse_sexprs(text, self.filename)
        if not exprs:
            raise PDDLSyntaxError(f"{self.filename or 'la entrada'} está vacío")
        if len(exprs) > 1:
            raise PDDLSyntaxError(
                "se esperaba una sola expresión (define ...) por fichero", exprs[1].location
            )
        define = self._list(exprs[0], "(define ...)")
        if not define.items or not self._is_symbol(define.items[0], "define"):
            raise PDDLSyntaxError("se esperaba (define ...)", define.location)
        if len(define.items) < 2:
            raise PDDLSyntaxError("falta (domain <nombre>) o (problem <nombre>)", define.location)
        header = self._list(define.items[1], "(domain <nombre>) o (problem <nombre>)")
        if len(header.items) != 2:
            raise PDDLSyntaxError(
                "se esperaba (domain <nombre>) o (problem <nombre>)", header.location
            )
        kind = self._symbol(header.items[0], "'domain' o 'problem'")
        name = self._declare(header.items[1], "el nombre")
        sections = [self._section(item) for item in define.items[2:]]
        if kind.value == "domain":
            document = self._hpdl_domain(name, sections)
        elif kind.value == "problem":
            document = self._hpdl_problem(name, sections)
        else:
            raise PDDLSyntaxError(
                f"se esperaba 'domain' o 'problem', no '{kind.value}'", kind.location
            )
        if self.spelling:
            document["spelling"] = dict(sorted(self.spelling.items()))
        return document

    def _hpdl_header(self, kind: str, name: str) -> JSONDict:
        document: JSONDict = {
            "version": HPDL_SCHEMA_VERSION,
            "kind": kind,
            "language": "hpdl",
            "name": name,
        }
        if self.filename is not None:
            document["source"] = self.filename
        return document

    # --- Dominio -----------------------------------------------------------------------

    def _hpdl_domain(self, name: str, sections: list[tuple[Symbol, SList]]) -> JSONDict:
        document = self._hpdl_header("domain", name)
        document.update(
            requirements=[],
            types=[],
            constants=[],
            predicates=[],
            functions=[],
            actions=[],
            durative_actions=[],
            derived=[],
            processes=[],
            events=[],
            tasks=[],
        )
        seen: set[str] = set()
        for keyword, section in sections:
            key = keyword.value
            if key not in _REPEATED:
                self._check_unique_section(key, keyword, seen)
            body = section.items[1:]
            if key == ":requirements":
                document["requirements"] = self._hpdl_requirements(body)
            elif key == ":customization":
                document["customization"] = self._customization(section)
            elif key == ":pyinit":
                document["pyinit"] = self._pyinit(section)
            elif key == ":types":
                document["types"] = self._types(body)
            elif key == ":constants":
                document["constants"] = self._objects(body)
            elif key == ":predicates":
                document["predicates"] = [self._predicate(item) for item in body]
            elif key == ":functions":
                document["functions"] = self._hpdl_functions(body)
            elif key == ":action":
                document["actions"].append(self._hpdl_action(section))
            elif key == ":durative-action":
                document["durative_actions"].append(self._hpdl_durative_action(section))
            elif key == ":derived":
                document["derived"].append(self._hpdl_derived(section))
            elif key == ":process":
                document["processes"].append(self._process(section))
            elif key == ":event":
                document["events"].append(self._event(section))
            elif key == ":task":
                document["tasks"].append(self._task(section))
            else:
                raise PDDLSyntaxError(
                    f"sección desconocida en un dominio HPDL: '{keyword.value}'", keyword.location
                )
        return document

    def _hpdl_requirements(self, items: tuple[SExpr, ...]) -> list[str]:
        requirements = []
        for item in items:
            symbol = self._symbol(item, "un requisito (:typing, :htn-expansion, ...)")
            if symbol.value not in HPDL_REQUIREMENTS:
                close = get_close_matches(symbol.value, sorted(HPDL_REQUIREMENTS), n=1)
                hint = f" (¿{close[0]}?)" if close else ""
                raise PDDLSyntaxError(
                    f"requisito de HPDL desconocido '{symbol.value}'{hint}", symbol.location
                )
            requirements.append(symbol.value)
        return requirements

    def _customization(self, section: SList) -> JSONDict:
        """``(:customization (= :time-unit :minutes) (= :time-format "…") …)``."""
        node: JSONDict = {}
        for item in section.items[1:]:
            entry = self._list(item, "(= :clave valor)")
            if len(entry.items) != 3 or not self._is_symbol(entry.items[0], "="):
                raise PDDLSyntaxError("se esperaba (= :clave valor)", entry.location)
            key = self._symbol(entry.items[1], "una clave de :customization")
            if key.value not in _CUSTOMIZATION:
                raise PDDLSyntaxError(
                    f"clave de :customization desconocida '{key.value}' (se admiten "
                    f"{', '.join(_CUSTOMIZATION)})",
                    key.location,
                )
            field = _CUSTOMIZATION[key.value]
            if field in node:
                raise PDDLSyntaxError(f"{key.value} repetida", key.location)
            value = entry.items[2]
            if field == "time_unit":
                unit = self._symbol(value, "una unidad de tiempo (:hours, :minutes, ...)")
                if unit.value not in _TIME_UNITS:
                    raise PDDLSyntaxError(
                        f"unidad de tiempo desconocida '{unit.value}'", unit.location
                    )
                node[field] = unit.value[1:]
            elif field == "time_format":
                node[field] = self._text(value, "el formato de las fechas entre comillas")
            else:
                node[field] = self._time_value(value)
        return self._with_loc(node, section)

    def _pyinit(self, section: SList) -> str:
        body = section.items[1:]
        if len(body) != 1 or not isinstance(body[0], Code):
            raise PDDLSyntaxError("se esperaba (:PyInit { <código Python> })", section.location)
        return body[0].value

    def _types(self, items: tuple[SExpr, ...]) -> list[JSONDict]:
        """Como en PDDL, pero con herencia múltiple (``a - (either b c)``)."""
        types = self._typed_list(items, lambda item: self._declare(item, "un nombre de tipo"))
        for node in types:
            if "type" in node:
                node["parent"] = node.pop("type")
        return types

    def _objects(self, items: tuple[SExpr, ...]) -> list[JSONDict]:
        return self._typed_list(items, lambda item: self._declare(item, "un nombre de objeto"))

    def _predicate(self, expr: SExpr) -> JSONDict:
        predicate = self._list(expr, "una declaración de predicado (nombre ?x ...)")
        if not predicate.items:
            raise PDDLSyntaxError("declaración de predicado vacía", predicate.location)
        node: JSONDict = {
            "name": self._declare(predicate.items[0], "el nombre del predicado"),
            "parameters": self._parameters(predicate.items[1:]),
        }
        return self._with_loc(node, predicate)

    def _hpdl_functions(self, items: tuple[SExpr, ...]) -> list[JSONDict]:
        """Como en PDDL, y cada declaración puede llevar detrás su código Python."""
        functions: list[JSONDict] = []
        pending: list[JSONDict] = []
        i = 0
        while i < len(items):
            item = items[i]
            if self._is_symbol(item, "-"):
                if i + 1 >= len(items) or not pending:
                    raise PDDLSyntaxError("'-' mal colocado en :functions", item.location)
                if not self._is_symbol(items[i + 1], "number"):
                    result_type = self._type_spec(items[i + 1], allow_either=True)
                    for declared in pending:
                        declared["type"] = result_type
                pending = []
                i += 2
                continue
            if isinstance(item, Code):
                if not functions or "code" in functions[-1]:
                    raise PDDLSyntaxError(
                        "el código { … } va detrás de la declaración de su función",
                        item.location,
                    )
                functions[-1]["code"] = item.value
                i += 1
                continue
            declaration = self._list(item, "una declaración de función (nombre ?x ...)")
            if not declaration.items:
                raise PDDLSyntaxError("declaración de función vacía", declaration.location)
            node: JSONDict = {
                "name": self._declare(declaration.items[0], "el nombre de la función"),
                "parameters": self._parameters(declaration.items[1:]),
            }
            functions.append(self._with_loc(node, declaration))
            pending.append(node)
            i += 1
        return functions

    def _hpdl_action(self, section: SList) -> JSONDict:
        node: JSONDict = {"name": self._action_name(section), "parameters": []}
        for keyword, value in self._action_fields(section):
            if keyword.value == ":parameters":
                node["parameters"] = self._parameters(
                    self._list(value, "la lista de parámetros").items
                )
            elif keyword.value == ":meta":
                node["meta"] = self._meta(value)
            elif keyword.value == ":precondition":
                if not self._is_empty_list(value):
                    node["precondition"] = self._formula(value)
            elif keyword.value == ":effect":
                if not self._is_empty_list(value):
                    node["effect"] = self._effect(value)
            elif keyword.value in (":duration", ":condition"):
                raise PDDLSyntaxError(
                    f"una :action no lleva {keyword.value}: una acción con duración es una "
                    ":durative-action",
                    keyword.location,
                )
            else:
                raise PDDLSyntaxError(
                    f"clave de acción desconocida '{keyword.value}'", keyword.location
                )
        return self._with_loc(node, section)

    def _hpdl_durative_action(self, section: SList) -> JSONDict:
        node: JSONDict = {"name": self._action_name(section), "parameters": [], "duration": []}
        has_duration = False
        for keyword, value in self._action_fields(section):
            if keyword.value == ":parameters":
                node["parameters"] = self._parameters(
                    self._list(value, "la lista de parámetros").items
                )
            elif keyword.value == ":meta":
                node["meta"] = self._meta(value)
            elif keyword.value == ":duration":
                has_duration = True
                node["duration"] = self._duration(value)
            elif keyword.value == ":condition":
                if not self._is_empty_list(value):
                    node["condition"] = self._timed_condition(value)
            elif keyword.value == ":effect":
                if not self._is_empty_list(value):
                    node["effect"] = self._timed_effect(value)
            else:
                raise PDDLSyntaxError(
                    f"clave de acción durativa desconocida '{keyword.value}'", keyword.location
                )
        if not has_duration:
            raise PDDLSyntaxError("falta :duration en la acción durativa", section.location)
        return self._with_loc(node, section)

    def _action_name(self, section: SList) -> str:
        if len(section.items) < 2:
            raise PDDLSyntaxError("falta el nombre de la acción", section.location)
        return self._declare(section.items[1], "el nombre de la acción")

    def _hpdl_derived(self, section: SList) -> JSONDict:
        """``(:derived (p ?x - t ...) <fórmula>)`` o ``(:derived (p ?x ...) { <código> })``."""
        rest = section.items[1:]
        self._arity(section, rest, 2, "(:derived (<predicado> <variables>) <fórmula o código>)")
        head = self._list(rest[0], "la cabeza (<predicado> <variables>) del predicado derivado")
        if not head.items:
            raise PDDLSyntaxError("cabeza de predicado derivado vacía", head.location)
        node: JSONDict = {
            "predicate": self._name(head.items[0], "el nombre del predicado derivado"),
            "parameters": self._parameters(head.items[1:]),
        }
        if isinstance(rest[1], Code):
            node["code"] = rest[1].value
        else:
            node["condition"] = self._formula(rest[1])
        return self._with_loc(node, section)

    def _meta(self, expr: SExpr) -> list[JSONDict]:
        """``((:tag <nombre> "<texto>") ...)``."""
        tags = []
        meta = self._list(expr, 'la lista de metadatos ((:tag <nombre> "<texto>") ...)')
        for item in meta.items:
            tag = self._list(item, '(:tag <nombre> "<texto>")')
            if len(tag.items) != 3 or not self._is_symbol(tag.items[0], ":tag"):
                raise PDDLSyntaxError('se esperaba (:tag <nombre> "<texto>")', tag.location)
            node = {
                "name": self._name(tag.items[1], "el nombre del metadato"),
                "text": self._text(tag.items[2], "el texto del metadato entre comillas"),
            }
            tags.append(self._with_loc(node, tag))
        return tags

    # --- Tareas y métodos --------------------------------------------------------------

    def _task(self, section: SList) -> JSONDict:
        """``(:task <nombre> :parameters (...) [:meta (...)] <métodos>)``."""
        items = section.items[1:]
        if not items:
            raise PDDLSyntaxError("falta el nombre de la tarea", section.location)
        node: JSONDict = {
            "name": self._declare(items[0], "el nombre de la tarea"),
            "parameters": [],
        }
        i = 1
        while i < len(items) and isinstance(items[i], Symbol):
            keyword = self._symbol(items[i], "una clave de tarea")
            if i + 1 >= len(items):
                raise PDDLSyntaxError(f"falta el valor de {keyword.value}", keyword.location)
            if keyword.value == ":parameters":
                node["parameters"] = self._parameters(
                    self._list(items[i + 1], "la lista de parámetros").items
                )
            elif keyword.value == ":meta":
                node["meta"] = self._meta(items[i + 1])
            else:
                raise PDDLSyntaxError(
                    f"clave de tarea desconocida '{keyword.value}' (se esperaba :parameters, "
                    ":meta o los métodos)",
                    keyword.location,
                )
            i += 2
        methods = list(items[i:])
        if len(methods) == 1 and self._is_method_wrapper(methods[0]):
            wrapper = self._list(methods[0], "la lista de métodos")
            j = 0
            while j < len(wrapper.items) and self._is_symbol_in(
                wrapper.items[j], frozenset({"!", ":random"})
            ):
                marker = self._symbol(wrapper.items[j], "'!' o ':random'")
                flag = "cut" if marker.value == "!" else "random"
                if node.get(flag):
                    raise PDDLSyntaxError(f"'{marker.value}' repetido", marker.location)
                node[flag] = True
                j += 1
            methods = list(wrapper.items[j:])
        node["methods"] = [self._method(item) for item in methods]
        return self._with_loc(node, section)

    def _is_method_wrapper(self, expr: SExpr) -> bool:
        return (
            isinstance(expr, SList)
            and bool(expr.items)
            and self._is_symbol_in(expr.items[0], frozenset({"!", ":random"}))
        )

    def _method(self, expr: SExpr) -> JSONDict:
        """``(:method <nombre> [:meta (...)] [:precondition φ] :tasks <red>)``."""
        method = self._list(expr, "un método (:method ...)")
        if len(method.items) < 2 or not self._is_symbol(method.items[0], ":method"):
            raise PDDLSyntaxError("se esperaba (:method <nombre> ...)", method.location)
        node: JSONDict = {"name": self._declare(method.items[1], "el nombre del método")}
        items = method.items[2:]
        seen: set[str] = set()
        i = 0
        while i < len(items):
            keyword = self._symbol(items[i], "una clave de método (:precondition, :tasks...)")
            if keyword.value == ":tasks":
                if i + 1 >= len(items):
                    raise PDDLSyntaxError("falta la red de :tasks", keyword.location)
                node["network"] = self._network(items[i + 1 :], keyword)
                break
            if i + 1 >= len(items):
                raise PDDLSyntaxError(f"falta el valor de {keyword.value}", keyword.location)
            if keyword.value in seen:
                raise PDDLSyntaxError(f"{keyword.value} repetido", keyword.location)
            seen.add(keyword.value)
            if keyword.value == ":meta":
                node["meta"] = self._meta(items[i + 1])
            elif keyword.value == ":precondition":
                if not self._is_empty_list(items[i + 1]):
                    node["precondition"] = self._formula(items[i + 1])
            else:
                raise PDDLSyntaxError(
                    f"clave de método desconocida '{keyword.value}'", keyword.location
                )
            i += 2
        if "network" not in node:
            raise PDDLSyntaxError("falta :tasks en el método", method.location)
        return self._with_loc(node, method)

    # --- Redes de tareas ---------------------------------------------------------------

    def _network(self, items: tuple[SExpr, ...], where: SExpr) -> JSONDict:
        """La red de ``:tasks``: una sola expresión o, si empieza por ``<`` o ``!``, varias."""
        if len(items) == 1:
            return self._network_value(items[0])
        children = self._elements(items)
        if len(children) == 1:
            return children[0]
        return self._with_loc({"kind": "sequence", "children": children}, where)

    def _network_value(self, expr: SExpr) -> JSONDict:
        if isinstance(expr, Bracket):
            return self._block("parallel", expr.items, expr)
        if isinstance(expr, Symbol):
            raise PDDLSyntaxError(
                f"se esperaba una red de tareas, no '{expr.value}'", expr.location
            )
        if not expr.items:
            return self._with_loc({"kind": "sequence", "children": []}, expr)
        head = expr.items[0]
        if isinstance(head, Symbol) and not self._is_symbol_in(head, frozenset({"!", "<"})):
            return self._leaf(expr)
        return self._block("sequence", expr.items, expr)

    def _block(self, kind: str, items: tuple[SExpr, ...], where: SExpr) -> JSONDict:
        """Un bloque (secuencia, ``[ ]`` o ``< >``), con sus restricciones de tiempo."""
        node: JSONDict = {"kind": kind}
        if len(items) > 1 and self._is_time_constraints(items[0]):
            constraints = self._time_constraints(items[0])
            if constraints:
                node["constraints"] = constraints
            items = items[1:]
        node["children"] = self._elements(items)
        return self._with_loc(node, where)

    def _elements(self, items: tuple[SExpr, ...]) -> list[JSONDict]:
        """Los elementos de un bloque: tareas, bloques, ``! <tarea>`` y ``< ... >``."""
        children: list[JSONDict] = []
        i = 0
        while i < len(items):
            item = items[i]
            if self._is_symbol(item, "!"):
                if i + 1 >= len(items) or not isinstance(items[i + 1], SList):
                    raise PDDLSyntaxError("se esperaba una tarea después de '!'", item.location)
                target = items[i + 1]
                if isinstance(target, Bracket) or not self._is_leaf(target):
                    raise PDDLSyntaxError(
                        "'!' solo puede ir delante de una tarea, una inline o (:achieve ...)",
                        item.location,
                    )
                leaf = self._leaf(self._list(target, "una tarea"))
                leaf["immediate"] = True
                children.append(leaf)
                i += 2
            elif self._is_symbol(item, "<"):
                end = self._closing_angle(items, i)
                children.append(self._block("permutation", items[i + 1 : end], item))
                i = end + 1
            elif isinstance(item, Symbol):
                raise PDDLSyntaxError(
                    f"se esperaba una tarea o un bloque, no '{item.value}'", item.location
                )
            else:
                children.append(self._network_value(item))
                i += 1
        return children

    def _closing_angle(self, items: tuple[SExpr, ...], start: int) -> int:
        depth = 0
        for j in range(start, len(items)):
            if self._is_symbol(items[j], "<"):
                depth += 1
            elif self._is_symbol(items[j], ">"):
                depth -= 1
                if depth == 0:
                    return j
        raise PDDLSyntaxError("'<' sin su '>'", items[start].location)

    def _is_leaf(self, expr: SExpr) -> bool:
        return (
            isinstance(expr, SList)
            and not isinstance(expr, Bracket)
            and bool(expr.items)
            and isinstance(expr.items[0], Symbol)
            and not self._is_symbol_in(expr.items[0], frozenset({"!", "<"}))
        )

    def _leaf(self, expr: SList) -> JSONDict:
        """Una tarea ``(t a b)``, una inline o ``(:achieve φ)``."""
        head = self._symbol(expr.items[0], "el nombre de la tarea")
        rest = expr.items[1:]
        if head.value in (":inline", ":!inline"):
            self._arity(expr, rest, 2, f"({head.value} <condición> <efecto>)")
            node: JSONDict = {"kind": "inline"}
            if head.value == ":!inline":
                node["cut"] = True
            if not self._is_empty_list(rest[0]):
                node["condition"] = self._formula(rest[0])
            if not self._is_empty_list(rest[1]):
                node["effect"] = self._effect(rest[1])
            return self._with_loc(node, expr)
        if head.value == ":achieve":
            self._arity(expr, rest, 1, "(:achieve <fórmula>)")
            node = {"kind": "achieve", "condition": self._formula(rest[0])}
            return self._with_loc(node, expr)
        if head.value.startswith(":"):
            raise PDDLSyntaxError(f"se esperaba una tarea, no '{head.value}'", head.location)
        node = {
            "kind": "task",
            "name": self._name(head, "el nombre de la tarea"),
            "args": self._arguments(rest),
        }
        return self._with_loc(node, expr)

    def _is_time_constraints(self, expr: SExpr) -> bool:
        if not isinstance(expr, SList) or isinstance(expr, Bracket):
            return False
        if not expr.items:
            return True
        if self._is_symbol(expr.items[0], "and"):
            return len(expr.items) > 1 and all(
                self._is_time_constraint(item) for item in expr.items[1:]
            )
        return self._is_time_constraint(expr)

    def _is_time_constraint(self, expr: SExpr) -> bool:
        return (
            isinstance(expr, SList)
            and len(expr.items) == 3
            and self._is_symbol_in(expr.items[0], _TIME_COMPARATORS)
            and isinstance(expr.items[1], Symbol)
            and expr.items[1].value in _TIME_VARIABLES
        )

    def _time_constraints(self, expr: SExpr) -> list[JSONDict]:
        constraints = self._list(expr, "las restricciones de tiempo")
        if not constraints.items:
            return []
        items = constraints.items[1:] if self._is_symbol(constraints.items[0], "and") else (expr,)
        result = []
        for item in items:
            constraint = self._list(item, "una restricción de tiempo")
            comparator = self._symbol(constraint.items[0], "un comparador")
            variable = self._symbol(constraint.items[1], "?start, ?end o ?duration")
            node = {
                "variable": _TIME_VARIABLES[variable.value],
                "comparator": comparator.value,
                "value": self._expression(constraint.items[2]),
            }
            result.append(self._with_loc(node, constraint))
        return result

    # --- Problema ----------------------------------------------------------------------

    def _hpdl_problem(self, name: str, sections: list[tuple[Symbol, SList]]) -> JSONDict:
        document = self._hpdl_header("problem", name)
        document.update(domain=None, requirements=[], objects=[], init=[], goal=None)
        seen: set[str] = set()
        for keyword, section in sections:
            key = keyword.value
            self._check_unique_section(key, keyword, seen)
            body = section.items[1:]
            if key == ":domain":
                if len(body) != 1:
                    raise PDDLSyntaxError("se esperaba (:domain <nombre>)", section.location)
                document["domain"] = self._name(body[0], "el nombre del dominio")
            elif key == ":requirements":
                document["requirements"] = self._hpdl_requirements(body)
            elif key == ":customization":
                document["customization"] = self._customization(section)
            elif key == ":pyinit":
                document["pyinit"] = self._pyinit(section)
            elif key == ":objects":
                document["objects"] = self._objects(body)
            elif key == ":init":
                document["init"] = [self._init_element(item) for item in body]
            elif key == ":tasks-goal":
                self._tasks_goal(section, document)
            elif key == ":goal":
                if len(body) != 1:
                    raise PDDLSyntaxError("se esperaba (:goal <fórmula>)", section.location)
                document["goal"] = self._formula(body[0])
            else:
                raise PDDLSyntaxError(
                    f"sección desconocida en un problema HPDL: '{keyword.value}'",
                    keyword.location,
                )
        if document["domain"] is None:
            raise PDDLSyntaxError("falta la sección (:domain <nombre>)", self._start(sections))
        if "tasks_goal" not in document:
            raise PDDLSyntaxError(
                "falta la red objetivo (:tasks-goal :tasks ...)", self._start(sections)
            )
        if document["goal"] is None:
            del document["goal"]  # el objetivo de estado es opcional en HPDL
        return document

    def _tasks_goal(self, section: SList, document: JSONDict) -> None:
        """``(:tasks-goal [:meta (...)] :tasks <red>)``."""
        items = section.items[1:]
        i = 0
        while i < len(items):
            keyword = self._symbol(items[i], ":tasks o :meta")
            if keyword.value == ":tasks":
                if i + 1 >= len(items):
                    raise PDDLSyntaxError("falta la red de :tasks", keyword.location)
                document["tasks_goal"] = self._network(items[i + 1 :], keyword)
                return
            if keyword.value == ":meta" and i + 1 < len(items):
                document["tasks_goal_meta"] = self._meta(items[i + 1])
                i += 2
            else:
                raise PDDLSyntaxError(
                    f"se esperaba :tasks o :meta, no '{keyword.value}'", keyword.location
                )
        raise PDDLSyntaxError("falta :tasks en la red objetivo", section.location)

    def _init_element(self, expr: SExpr) -> JSONDict:
        """Como en PDDL, más ``(between a and b [and every n] <átomo>)`` y fechas en ``at``."""
        element = self._list(expr, "un átomo")
        head = element.items[0] if element.items else None
        if head is None:
            return super()._init_element(expr)
        if self._is_symbol(head, "between"):
            return self._window(element)
        if (
            self._is_symbol(head, "at")
            and len(element.items) == 3
            and isinstance(element.items[1], Text)
        ):
            node = {
                "op": "at",
                "time": self._time_value(element.items[1]),
                "literal": self._literal(element.items[2]),
            }
            return self._with_loc(node, element)
        return super()._init_element(expr)

    def _window(self, element: SList) -> JSONDict:
        items = element.items[1:]
        form = "(between <instante> and <instante> [and every <número>] <átomo>)"
        if len(items) not in (4, 7) or not self._is_symbol(items[1], "and"):
            raise PDDLSyntaxError(f"se esperaba {form}", element.location)
        node: JSONDict = {
            "op": "between",
            "from": self._time_value(items[0]),
            "to": self._time_value(items[2]),
        }
        if len(items) == 7:
            if not (self._is_symbol(items[3], "and") and self._is_symbol(items[4], "every")):
                raise PDDLSyntaxError(f"se esperaba {form}", element.location)
            node["every"] = self._number(items[5])
        node["literal"] = self._literal(items[-1])
        if node["literal"]["op"] == "not":
            raise PDDLSyntaxError(
                f"una ventana dice cuándo es cierto un átomo, no un literal negado: {form}",
                element.location,
            )
        return self._with_loc(node, element)

    def _time_value(self, expr: SExpr) -> float | JSONDict:
        """Un instante: un número, o una fecha entre comillas (en el formato de
        ``:time-format``)."""
        if isinstance(expr, Text):
            return self._with_loc({"date": expr.value}, expr)
        return self._number(expr)

    # --- Fórmulas, efectos y expresiones -----------------------------------------------

    def _formula(self, expr: SExpr) -> JSONDict:
        formula = self._list(expr, "una fórmula")
        if not formula.items:
            raise PDDLSyntaxError("fórmula vacía", formula.location)
        head = formula.items[0]
        rest = formula.items[1:]
        if isinstance(head, Symbol):
            op = head.value
            if op == "!":
                self._arity(formula, rest, 1, "(! <fórmula>)")
                return self._with_loc({"op": "cut", "arg": self._formula(rest[0])}, formula)
            if op == ":sortby":
                return self._sortby(formula)
            if op == "bind":
                self._arity(formula, rest, 2, "(bind ?variable <expresión>)")
                node: JSONDict = {
                    "op": "bind",
                    "variable": self._variable(rest[0]),
                    "value": self._value(rest[1]),
                }
                return self._with_loc(node, formula)
            if op == ":print":
                return self._print(formula)
            if op in _INEQUALITIES:
                self._arity(formula, rest, 2, f"({op} <término> <término>)")
                if all(self._is_term(item) or isinstance(item, SList) for item in rest) and any(
                    self._is_term(item) for item in rest
                ):
                    node = {"op": "!=", "args": [self._term(rest[0]), self._term(rest[1])]}
                else:
                    node = {
                        "op": "compare",
                        "comparator": "!=",
                        "left": self._expression(rest[0]),
                        "right": self._expression(rest[1]),
                    }
                return self._with_loc(node, formula)
        return super()._formula(expr)

    def _sortby(self, formula: SList) -> JSONDict:
        """``(:sortby ?v :asc ?w :desc <fórmula>)``."""
        rest = formula.items[1:]
        if len(rest) < 3 or len(rest) % 2 == 0:
            raise PDDLSyntaxError(
                "se esperaba (:sortby ?v :asc|:desc ... <fórmula>)", formula.location
            )
        keys = []
        for i in range(0, len(rest) - 1, 2):
            order = self._symbol(rest[i + 1], ":asc o :desc")
            if order.value not in (":asc", ":desc"):
                raise PDDLSyntaxError(
                    f"se esperaba :asc o :desc, no '{order.value}'", order.location
                )
            keys.append({"variable": self._variable(rest[i]), "order": order.value[1:]})
        node = {"op": "sortby", "keys": keys, "arg": self._formula(rest[-1])}
        return self._with_loc(node, formula)

    def _print(self, formula: SList) -> JSONDict:
        """``(:print "texto")``, ``(:print ?x ...)`` o ``(:print <fórmula>)``: siempre cierto."""
        args: list[JSONDict | str] = []
        for item in formula.items[1:]:
            if isinstance(item, Text):
                args.append({"text": item.value})
            elif isinstance(item, SList):
                args.append(self._formula(item))
            else:
                args.append(self._term(item))
        return self._with_loc({"op": "print", "args": args}, formula)

    def _value(self, expr: SExpr) -> JSONDict | str:
        """El valor de un ``bind``: un término, un número o una expresión."""
        if self._is_term(expr):
            return self._term(expr)
        return self._expression(expr)

    def _atom(self, atom: SList) -> JSONDict:
        """Un átomo cuyos argumentos pueden ser variables con tipo (``?y - pieza``)."""
        if not atom.items:
            raise PDDLSyntaxError("átomo vacío", atom.location)
        predicate = self._name(atom.items[0], "el nombre del predicado")
        node = {"op": "atom", "predicate": predicate, "args": self._arguments(atom.items[1:])}
        return self._with_loc(node, atom)

    def _arguments(self, items: tuple[SExpr, ...]) -> list[str | JSONDict]:
        """Argumentos de un átomo o de una tarea: términos, y variables con su tipo detrás."""
        args: list[str | JSONDict] = []
        i = 0
        while i < len(items):
            item = items[i]
            if self._is_symbol(item, "-"):
                if not args or not isinstance(args[-1], str) or not args[-1].startswith("?"):
                    raise PDDLSyntaxError("'-' tiene que ir detrás de una variable", item.location)
                if i + 1 >= len(items):
                    raise PDDLSyntaxError("falta el tipo después de '-'", item.location)
                args[-1] = {"variable": args[-1], "type": self._type_spec(items[i + 1], True)}
                i += 2
            else:
                if isinstance(item, Symbol) and _NUMBER.match(item.value):
                    raise PDDLSyntaxError(
                        f"'{item.value}': los números como argumentos de un predicado o una "
                        "tarea todavía no se admiten",
                        item.location,
                    )
                args.append(self._term(item))
                i += 1
        return args

    def _effect(
        self, expr: SExpr, *, conditional: bool = False, context: str = "dentro de 'when'"
    ) -> JSONDict:
        """Como en PDDL, más ``(:maintain <átomo>)`` y ``(not (:maintain <átomo>))``."""
        effect = self._list(expr, "un efecto")
        items = effect.items
        if items and self._is_symbol(items[0], ":maintain"):
            self._arity(effect, items[1:], 1, "(:maintain <átomo>)")
            node = {"op": "maintain", "arg": self._atom(self._list(items[1], "un átomo"))}
            return self._with_loc(node, effect)
        if (
            len(items) == 2
            and self._is_symbol(items[0], "not")
            and isinstance(items[1], SList)
            and items[1].items
            and self._is_symbol(items[1].items[0], ":maintain")
        ):
            inner = items[1]
            self._arity(inner, inner.items[1:], 1, "(not (:maintain <átomo>))")
            node = {"op": "release", "arg": self._atom(self._list(inner.items[1], "un átomo"))}
            return self._with_loc(node, effect)
        return super()._effect(expr, conditional=conditional, context=context)

    def _fluent(self, expr: SList) -> JSONDict:
        """Como en PDDL, y también con números como argumentos (en SIADEX, los de una función
        con código Python, como ``(doble 21)``)."""
        if not expr.items:
            raise PDDLSyntaxError("función vacía", expr.location)
        name = self._name(expr.items[0], "el nombre de la función")
        args: list[Any] = []
        for item in expr.items[1:]:
            if isinstance(item, Name) and _NUMBER.match(item.value):
                args.append(float(item.value))
            else:
                args.append(self._term(item))
        return self._with_loc({"op": "fluent", "function": name, "args": args}, expr)

    def _expression(self, expr: SExpr) -> JSONDict:
        """Como en PDDL, más ``(:abs x)``, ``(:sqrt x)``, ``(:pow x y)`` y variables (las que
        liga ``bind``, y los instantes ``?start`` y ``?end`` de las redes y las inlines)."""
        if (
            isinstance(expr, Symbol)
            and not isinstance(expr, (Text, Code))
            and expr.value != "?duration"
            and self._variable_re.match(expr.value)
        ):
            return self._with_loc({"op": "variable", "name": expr.value}, expr)
        if isinstance(expr, SList) and expr.items and isinstance(expr.items[0], Symbol):
            op = expr.items[0].value
            if op in _HPDL_OPERATORS:
                count = _HPDL_OPERATORS[op]
                rest = expr.items[1:]
                self._arity(expr, rest, count, f"({op} " + "<expresión> " * count + ")")
                node = {"op": op[1:], "args": [self._expression(item) for item in rest]}
                return self._with_loc(node, expr)
        return super()._expression(expr)

    # --- Acciones durativas --------------------------------------------------------------

    def _timed_condition(self, expr: SExpr) -> JSONDict:
        """Como en PDDL, más ``between``, ``(at <expresión> φ)`` y fórmulas sin momento (que
        valen al empezar)."""
        condition = self._list(expr, "una condición temporal")
        if not condition.items:
            raise PDDLSyntaxError("condición vacía", condition.location)
        head = condition.items[0]
        rest = condition.items[1:]
        if self._is_symbol(head, "between"):
            return self._between_condition(condition)
        if self._is_symbol(head, "and"):
            node: JSONDict = {"op": "and", "args": [self._timed_condition(i) for i in rest]}
            return self._with_loc(node, condition)
        if self._is_symbol(head, "forall"):
            return super()._timed_condition(expr)
        if self._timed_op(condition, allow_overall=True) is not None:
            return super()._timed_condition(expr)
        if self._is_symbol(head, "at") and len(rest) == 2:
            node = {
                "op": "at-time",
                "time": self._expression(rest[0]),
                "arg": self._formula(rest[1]),
            }
            return self._with_loc(node, condition)
        node = {"op": "at-start", "arg": self._formula(condition), "implicit": True}
        return self._with_loc(node, condition)

    def _between_condition(self, condition: SList) -> JSONDict:
        """``(between <instante> and <instante> φ)``, con ``at start``, ``at end`` o
        ``at <expresión>`` como instantes."""
        items = list(condition.items[1:])
        form = "(between <instante> and <instante> <fórmula>)"
        start, items = self._time_point(items, condition, form)
        if not items or not self._is_symbol(items[0], "and"):
            raise PDDLSyntaxError(f"se esperaba {form}", condition.location)
        end, items = self._time_point(items[1:], condition, form)
        if len(items) != 1:
            raise PDDLSyntaxError(f"se esperaba {form}", condition.location)
        node = {"op": "between", "from": start, "to": end, "arg": self._formula(items[0])}
        return self._with_loc(node, condition)

    def _time_point(
        self, items: list[SExpr], where: SList, form: str
    ) -> tuple[str | JSONDict, list[SExpr]]:
        if len(items) < 2 or not self._is_symbol(items[0], "at"):
            raise PDDLSyntaxError(f"se esperaba {form}", where.location)
        if self._is_symbol(items[1], "start"):
            return "at-start", items[2:]
        if self._is_symbol(items[1], "end"):
            return "at-end", items[2:]
        return {"time": self._expression(items[1])}, items[2:]

    def _timed_effect(self, expr: SExpr, *, conditional: bool = False) -> JSONDict:
        """Como en PDDL, más ``(at <expresión> <efecto>)``."""
        effect = self._list(expr, "un efecto temporal")
        items = effect.items
        if (
            len(items) == 3
            and self._is_symbol(items[0], "at")
            and not self._is_symbol_in(items[1], frozenset({"start", "end"}))
            and isinstance(items[2], SList)
        ):
            node = {
                "op": "at-time",
                "time": self._expression(items[1]),
                "arg": self._effect(items[2], conditional=True, context="dentro de (at ...)"),
            }
            return self._with_loc(node, effect)
        return super()._timed_effect(expr, conditional=conditional)

    # --- Utilidades --------------------------------------------------------------------

    def _declare(self, expr: SExpr, expected: str) -> str:
        """Un nombre que se declara: guarda su grafía si no está en minúsculas."""
        name = self._name(expr, expected)
        if isinstance(expr, Name) and expr.spelling != name:
            self.spelling.setdefault(name, expr.spelling)
        return name

    def _text(self, expr: SExpr, expected: str) -> str:
        if not isinstance(expr, Text):
            raise PDDLSyntaxError(f"se esperaba {expected}", expr.location)
        return expr.value

    def _list(self, expr: SExpr, expected: str) -> SList:
        if isinstance(expr, Bracket):
            raise PDDLSyntaxError(
                f"se esperaba {expected}, no un bloque [ ] (solo van en las redes de tareas)",
                expr.location,
            )
        return super()._list(expr, expected)

    def _symbol(self, expr: SExpr, expected: str) -> Symbol:
        if isinstance(expr, Text):
            raise PDDLSyntaxError(f"se esperaba {expected}, no una cadena", expr.location)
        if isinstance(expr, Code):
            raise PDDLSyntaxError(f"se esperaba {expected}, no código {{ … }}", expr.location)
        return super()._symbol(expr, expected)

    def _is_term(self, expr: SExpr) -> bool:
        return not isinstance(expr, (Text, Code)) and super()._is_term(expr)
