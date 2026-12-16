"""Fase 2 de HPDL: tareas compuestas, métodos, redes de tareas y variables libres.

El loader (:mod:`pyplanner.loader.loader`) carga lo que HPDL comparte con PDDL. Este módulo
añade lo jerárquico y lo que HPDL tiene distinto:

* **Variables libres.** En HPDL, la precondición de un método liga variables que no son
  parámetros de su tarea, y la red las usa. Lo mismo hacen las condiciones de las inlines y la
  precondición de una acción. Esas variables son del método (o de la acción), y su tipo se
  infiere de dónde aparecen:
  - la anotación ``?y - T`` en un literal;
  - si no la hay, el tipo más específico de los argumentos de predicados, funciones y tareas
    donde aparece;
  - si no aparece en ninguno, ``object``.
  Las que liga ``bind`` a un número son numéricas, y pueden ser argumentos de una función con
  código. En una acción, las variables libres de la precondición pasan a un ``exists`` (las de
  objetos todavía no pueden aparecer en el efecto). Las que liga
  por primera vez la condición de un ``when`` son propias del ``when``
  (:attr:`~pyplanner.loader.ast.When.variables`): su efecto se aplica una vez por cada
  ligadura.
* **Redes.** Cada tarea de una red tiene que ser una tarea compuesta o una acción declarada, con
  la aridad y los tipos de su declaración. Los métodos de una tarea tienen nombres distintos,
  pero pueden llamarse como cualquier otra cosa (en HPDL van dentro de su tarea).
* **La red objetivo** del problema puede tener variables: se infieren igual, de las tareas que
  las usan.

Lo que el planificador todavía no usa da un error de «todavía no» (:func:`check_supported`):
del tiempo de HPDL, los instantes intermedios de una acción durativa; ``:achieve``, las
funciones de objetos y la herencia múltiple de tipos.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.loader.ast import (
    OBJECT,
    Action,
    CompoundTask,
    Domain,
    DurativeAction,
    Function,
    Inline,
    Method,
    Network,
    Parallel,
    Parameter,
    Permutation,
    Predicate,
    Sequence,
    TaskCall,
    TimeConstraint,
)
from pyplanner.names import fold
from pyplanner.requirements import NUMERIC_EFFECTS

if TYPE_CHECKING:
    from pyplanner.loader.loader import _Context, _Scope

JSON = Mapping[str, Any]

#: Tipo de las variables numéricas (las que liga ``bind`` a un número).
NUMBER = "number"

_TIME = "el tiempo de HPDL"
_TIME_VARIABLES = ("?start", "?end")


# --- Lo que todavía no se admite ------------------------------------------------------------


def check_supported(ctx: "_Context", document: JSON) -> None:
    """Da un error de «todavía no» con lo primero que el planificador aún no admite, y uno de
    semántica si un proceso o un evento usa el control de la búsqueda."""
    for what, node, path in _unsupported(document):
        ctx.fail(f"todavía no se admite {what}", node, path, UnsupportedFeatureError)
    for key, kind in (("processes", "un proceso"), ("events", "un evento")):
        for i, happening in enumerate(document.get(key, [])):
            for node, path in _walk(happening, f"{key}[{i}]"):
                if node.get("op") in _SEARCH_CONTROL:
                    ctx.fail(
                        f"{_SEARCH_CONTROL[node['op']]} no tiene sentido en {kind}: los procesos y "
                        "los eventos no los elige la búsqueda, ocurren solos",
                        node,
                        path,
                    )


#: Lo de HPDL que solo tiene sentido en lo que elige la búsqueda (acciones, métodos e inlines).
_SEARCH_CONTROL = {
    "cut": "el corte",
    "sortby": ":sortby",
    "bind": "bind",
    "print": ":print",
    "maintain": ":maintain",
    "release": "(not (:maintain …))",
}


def _unsupported(document: JSON) -> Iterator[tuple[str, JSON, str]]:
    for i, node in enumerate(document.get("types", [])):
        if isinstance(node.get("parent"), list):
            yield "la herencia múltiple de tipos", node, f"types[{i}].parent"
    for i, node in enumerate(document.get("functions", [])):
        if "type" in node:
            yield "una función de objetos en HPDL", node, f"functions[{i}]"
    for i, node in enumerate(document.get("durative_actions", [])):
        for part in ("condition", "effect"):
            for item, path in _walk(node.get(part, {}), f"durative_actions[{i}].{part}"):
                if item.get("op") == "at-time" or (
                    item.get("op") == "between"
                    and (item["from"], item["to"]) != ("at-start", "at-end")
                ):
                    yield "un instante intermedio en una acción durativa", item, path
    for i, task in enumerate(document.get("tasks", [])):
        for j, method in enumerate(task["methods"]):
            yield from _network_unsupported(method["network"], f"tasks[{i}].methods[{j}].network")
    if "tasks_goal" in document:
        yield from _network_unsupported(document["tasks_goal"], "tasks_goal")
    for node, path in _walk(document, ""):
        if node.get("op") == "variable" and node.get("name") in _TIME_VARIABLES:
            yield f"'{node['name']}' fuera de una restricción y de un efecto: {_TIME}", node, path


def _network_unsupported(node: JSON, path: str) -> Iterator[tuple[str, JSON, str]]:
    if node["kind"] == "achieve":
        yield "(:achieve ...): ni SIADEX ni el manual de HPDL dicen qué hace", node, path
    for i, child in enumerate(node.get("children", [])):
        yield from _network_unsupported(child, f"{path}.children[{i}]")


def _walk(node: Any, path: str) -> Iterator[tuple[JSON, str]]:
    if isinstance(node, Mapping):
        yield node, path
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _walk(value, f"{path}[{i}]")


# --- Variables libres -------------------------------------------------------------------------


@dataclass
class Signatures:
    """Las firmas con las que se infieren los tipos de las variables libres."""

    predicates: Mapping[str, Predicate]
    functions: Mapping[str, Function]
    actions: Mapping[str, Action | DurativeAction] = field(default_factory=dict)
    tasks: Mapping[str, tuple[Parameter, ...]] = field(default_factory=dict)

    def task_parameters(self, name: str) -> tuple[Parameter, ...] | None:
        if name in self.tasks:
            return self.tasks[name]
        action = self.actions.get(name)
        return action.parameters if action is not None else None


@dataclass
class FreeVariables:
    """Las variables libres de un método, una acción o la red objetivo, en orden de
    aparición, con lo que se sabe de cada una."""

    order: list[str] = field(default_factory=list)
    #: Tipos escritos (``?y - T``) y tipos de los argumentos donde aparece.
    annotations: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    candidates: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    numeric: set[str] = field(default_factory=set)
    as_object: set[str] = field(default_factory=set)
    #: Dónde aparece primero, para los errores.
    first: dict[str, tuple[JSON, str]] = field(default_factory=dict)


class _Collector:
    """Recorre los nodos JSON y recoge las variables que no están en ``bound``."""

    def __init__(
        self, signatures: Signatures, bound: set[str], reserved: frozenset[str] = frozenset()
    ) -> None:
        self.signatures = signatures
        self.bound = bound
        #: Variables ligadas fuera que no se pueden usar aquí: no son propias de un ``when``.
        self.reserved = reserved
        self.free = FreeVariables()

    def see(
        self,
        name: str,
        node: JSON,
        path: str,
        local: frozenset[str],
        *,
        types: tuple[str, ...] | None = None,
        annotation: tuple[str, ...] | None = None,
        numeric: bool = False,
        as_object: bool = False,
    ) -> None:
        name = fold(name)
        if not name.startswith("?") or name in self.bound or name in local:
            return
        free = self.free
        if name not in free.first:
            free.order.append(name)
            free.first[name] = (node, path)
        if types is not None:
            free.candidates.setdefault(name, []).append(types)
        if annotation is not None:
            free.annotations.setdefault(name, []).append(annotation)
        if numeric:
            free.numeric.add(name)
        if as_object:
            free.as_object.add(name)

    def arguments(
        self,
        args: list[Any],
        parameters: tuple[Parameter, ...] | None,
        node: JSON,
        path: str,
        local: frozenset[str],
    ) -> None:
        for i, arg in enumerate(args):
            types = parameters[i].types if parameters is not None and i < len(parameters) else None
            if isinstance(arg, Mapping) and "variable" in arg:
                annotation = _type_names(arg["type"])
                self.see(
                    arg["variable"],
                    node,
                    path,
                    local,
                    types=types,
                    annotation=annotation,
                    as_object=True,
                )
            elif isinstance(arg, str):
                self.see(arg, node, path, local, types=types, as_object=True)
            else:
                self.expression(arg, path, local)

    def formula(self, node: JSON, path: str, local: frozenset[str] = frozenset()) -> None:
        op = node["op"]
        if op == "atom":
            predicate = self.signatures.predicates.get(fold(node["predicate"]))
            parameters = predicate.parameters if predicate is not None else None
            self.arguments(node["args"], parameters, node, path, local)
        elif op in ("=", "!="):
            self.arguments(node["args"], None, node, path, local)
        elif op == "compare":
            self.expression(node["left"], f"{path}.left", local)
            self.expression(node["right"], f"{path}.right", local)
        elif op in ("and", "or", "imply"):
            for i, arg in enumerate(node["args"]):
                self.formula(arg, f"{path}.args[{i}]", local)
        elif op in ("not", "cut", "preference"):
            self.formula(node["arg"], f"{path}.arg", local)
        elif op in ("exists", "forall"):
            names = frozenset(fold(p["name"]) for p in node["parameters"])
            self.formula(node["arg"], f"{path}.arg", local | names)
        elif op == "sortby":
            for key in node["keys"]:
                self.see(key["variable"], node, path, local)
            self.formula(node["arg"], f"{path}.arg", local)
        elif op == "bind":
            value = node["value"]
            if isinstance(value, str):
                self.see(node["variable"], node, path, local, as_object=True)
                self.see(value, node, path, local, as_object=True)
            else:
                self.see(node["variable"], node, path, local, numeric=True)
                self.expression(value, f"{path}.value", local)
        elif op == "print":
            for i, arg in enumerate(node["args"]):
                if isinstance(arg, str):
                    self.see(arg, node, path, local)
                elif "op" in arg:
                    self.formula(arg, f"{path}.args[{i}]", local)

    def expression(self, node: Any, path: str, local: frozenset[str]) -> None:
        if not isinstance(node, Mapping):
            return
        op = node["op"]
        if op == "variable":
            self.see(node["name"], node, path, local, numeric=True)
        elif op == "fluent":
            function = self.signatures.functions.get(fold(node["function"]))
            parameters = function.parameters if function is not None else None
            if function is not None and function.code is not None:
                # Con código, un argumento puede ser también una variable numérica de bind.
                for i, arg in enumerate(node["args"]):
                    if isinstance(arg, str):
                        types = parameters[i].types if parameters and i < len(parameters) else None
                        self.see(arg, node, path, local, types=types)
                return
            self.arguments(node["args"], parameters, node, path, local)
        elif "args" in node:
            for i, arg in enumerate(node["args"]):
                self.expression(arg, f"{path}.args[{i}]", local)

    def effect(self, node: JSON, path: str, local: frozenset[str] = frozenset()) -> None:
        op = node["op"]
        if op == "and":
            for i, arg in enumerate(node["args"]):
                self.effect(arg, f"{path}.args[{i}]", local)
        elif op in ("not", "maintain", "release"):
            self.formula(node["arg"], f"{path}.arg", local)
        elif op == "atom":
            self.formula(node, path, local)
        elif op == "forall":
            names = frozenset(fold(p["name"]) for p in node["parameters"])
            self.effect(node["arg"], f"{path}.arg", local | names)
        elif op == "when":
            # Las variables que la condición liga por primera vez son propias del when.
            own = _Collector(
                self.signatures, {*self.bound, *local, *self.free.first, *self.reserved}
            )
            own.formula(node["condition"], f"{path}.condition")
            inner = local | frozenset(own.free.order)
            self.formula(node["condition"], f"{path}.condition", inner)
            self.effect(node["arg"], f"{path}.arg", inner)
        else:  # efecto numérico
            self.expression(node["fluent"], f"{path}.fluent", local)
            if isinstance(node["value"], Mapping):
                self.expression(node["value"], f"{path}.value", local)

    def timed_effect(self, node: JSON, path: str, local: frozenset[str] = frozenset()) -> None:
        """Un efecto de una acción durativa."""
        op = node["op"]
        if op == "and":
            for i, arg in enumerate(node["args"]):
                self.timed_effect(arg, f"{path}.args[{i}]", local)
        elif op == "forall":
            names = frozenset(fold(p["name"]) for p in node["parameters"])
            self.timed_effect(node["arg"], f"{path}.arg", local | names)
        elif op == "when":
            self.timed_condition(node["condition"], f"{path}.condition", local)
            self.timed_effect(node["arg"], f"{path}.arg", local)
        elif op in ("at-start", "at-end"):
            self.effect(node["arg"], f"{path}.arg", local)
        else:  # efecto continuo
            self.effect(node, path, local)

    def timed_condition(self, node: JSON, path: str, local: frozenset[str]) -> None:
        op = node["op"]
        if op == "and":
            for i, arg in enumerate(node["args"]):
                self.timed_condition(arg, f"{path}.args[{i}]", local)
        elif op == "forall":
            names = frozenset(fold(p["name"]) for p in node["parameters"])
            self.timed_condition(node["arg"], f"{path}.arg", local | names)
        else:
            self.formula(node["arg"], f"{path}.arg", local)

    def network(self, node: JSON, path: str) -> None:
        kind = node["kind"]
        if kind == "task":
            parameters = self.signatures.task_parameters(fold(node["name"]))
            self.arguments(node["args"], parameters, node, path, frozenset())
        elif kind == "inline":
            if "condition" in node:
                self.formula(node["condition"], f"{path}.condition")
            if "effect" in node:
                self.effect(node["effect"], f"{path}.effect")
        else:
            for i, constraint in enumerate(node.get("constraints", [])):
                self.expression(constraint["value"], f"{path}.constraints[{i}]", frozenset())
            for i, child in enumerate(node.get("children", [])):
                self.network(child, f"{path}.children[{i}]")


def _type_names(spec: str | list[str]) -> tuple[str, ...]:
    names = [spec] if isinstance(spec, str) else spec
    return tuple(dict.fromkeys(fold(name) for name in names))


def resolve_variables(
    ctx: "_Context", free: FreeVariables, domain: Domain
) -> tuple[tuple[Parameter, ...], tuple[str, ...]]:
    """Los tipos de las variables libres: las de objetos (con su tipo) y las numéricas."""
    objects: list[Parameter] = []
    numeric: list[str] = []
    for name in free.order:
        node, path = free.first[name]
        if name in free.numeric:
            if name in free.as_object:
                ctx.fail(f"la variable '{name}' se usa como número y como objeto", node, path)
            numeric.append(name)
            continue
        annotations = free.annotations.get(name, [])
        if annotations:
            types = annotations[0]
            for other in annotations[1:]:
                if other != types:
                    ctx.fail(
                        f"la variable '{name}' tiene dos tipos escritos distintos "
                        f"({' | '.join(types)} y {' | '.join(other)})",
                        node,
                        path,
                    )
        else:
            types = _most_specific(ctx, name, free.candidates.get(name, []), domain, node, path)
        for type_name in types:
            if type_name not in ctx.known_types:
                ctx.fail(f"tipo '{type_name}' no declarado", node, path)
        objects.append(Parameter(name, types))
    return tuple(objects), tuple(numeric)


def _most_specific(
    ctx: "_Context",
    name: str,
    candidates: list[tuple[str, ...]],
    domain: Domain,
    node: JSON,
    path: str,
) -> tuple[str, ...]:
    """El tipo más específico de los argumentos donde aparece una variable; ``object`` si no
    aparece en ninguno. Dos tipos sin relación entre sí son un error."""
    best: tuple[str, ...] = (OBJECT,)
    for types in candidates:
        if domain.is_subtype(types, best):
            best = types
        elif not domain.is_subtype(best, types):
            ctx.fail(
                f"la variable '{name}' aparece donde se espera {' | '.join(best)} y donde se "
                f"espera {' | '.join(types)}, que no tienen relación",
                node,
                path,
            )
    return best


def method_variables(
    ctx: "_Context",
    signatures: Signatures,
    parameters: tuple[Parameter, ...],
    method: JSON,
    path: str,
    domain: Domain,
) -> tuple[tuple[Parameter, ...], tuple[str, ...]]:
    """Las variables de un método que no son parámetros de su tarea."""
    collector = _Collector(signatures, {p.name for p in parameters})
    if "precondition" in method:
        collector.formula(method["precondition"], f"{path}.precondition")
    collector.network(method["network"], f"{path}.network")
    return resolve_variables(ctx, collector.free, domain)


def action_variables(
    ctx: "_Context",
    signatures: Signatures,
    parameters: tuple[Parameter, ...],
    action: JSON,
    path: str,
    domain: Domain,
) -> tuple[tuple[Parameter, ...], tuple[str, ...]]:
    """Las variables libres de la precondición de una acción: las de objetos todavía no pueden
    salir en su efecto (las numéricas, sí)."""
    collector = _Collector(signatures, {p.name for p in parameters})
    if "precondition" in action:
        collector.formula(action["precondition"], f"{path}.precondition")
    objects, numeric = resolve_variables(ctx, collector.free, domain)
    if objects or numeric:
        reserved = frozenset((*(p.name for p in objects), *numeric))
        effect = _Collector(signatures, {p.name for p in parameters}, reserved)
        if "effect" in action:
            effect.effect(action["effect"], f"{path}.effect")
        for name in effect.free.order:
            node, where = effect.free.first[name]
            if name in numeric and name in effect.free.as_object:
                ctx.fail(f"la variable '{name}' se usa como número y como objeto", node, where)
            if name in {p.name for p in objects}:
                ctx.fail(
                    f"todavía no se admite que el efecto use '{name}', que liga la "
                    "precondición sin ser un parámetro de la acción",
                    node,
                    where,
                    UnsupportedFeatureError,
                )
    return objects, numeric


def numeric_equalities(document: JSON) -> JSON:
    """El dominio con cada ``(= (f …) ?v)`` o ``(!= (f …) ?v)`` sobre una función numérica
    ``f`` convertido en una comparación numérica: en HPDL, ``?v`` es una variable que liga
    ``bind`` a un número. La fase 1 no sabe qué funciones son numéricas y lo lee como una
    igualdad de objetos (las funciones de objetos llevan tipo)."""
    numeric = {fold(f["name"]) for f in document.get("functions", []) if "type" not in f}
    if not numeric:
        return document

    def is_numeric(arg: Any) -> bool:
        return (
            isinstance(arg, Mapping)
            and arg.get("op") == "fluent"
            and fold(arg["function"]) in numeric
        )

    def expression(arg: Any) -> Any:
        return {"op": "variable", "name": arg} if isinstance(arg, str) else arg

    def convert(node: Any) -> Any:
        if isinstance(node, list):
            items = [convert(item) for item in node]
            return node if all(a is b for a, b in zip(items, node, strict=True)) else items
        if not isinstance(node, Mapping):
            return node
        args = node.get("args")
        if (
            node.get("op") in ("=", "!=")
            and isinstance(args, list)
            and len(args) == 2
            and any(is_numeric(arg) for arg in args)
            and all(
                is_numeric(arg) or (isinstance(arg, str) and arg.startswith("?")) for arg in args
            )
        ):
            converted = {
                "op": "compare",
                "comparator": node["op"],
                "left": expression(args[0]),
                "right": expression(args[1]),
            }
            if "loc" in node:
                converted["loc"] = node["loc"]
            return converted
        changed = {key: convert(value) for key, value in node.items()}
        return node if all(changed[k] is node[k] for k in node) else changed

    return cast(JSON, convert(document))


def time_points(document: JSON) -> JSON:
    """El documento con ``?start`` y ``?end`` como puntos de tiempo en los valores de los efectos
    numéricos (``(assign (f) ?start)``): no son variables."""

    def value(node: Any) -> Any:
        name = node.get("name") if isinstance(node, Mapping) else node
        if isinstance(name, str) and fold(name) in _TIME_VARIABLES:
            loc = {"loc": node["loc"]} if isinstance(node, Mapping) and "loc" in node else {}
            return {"op": "time-point", "point": fold(name)[1:], **loc}
        if isinstance(node, Mapping) and "args" in node and node["op"] != "fluent":
            return {**node, "args": [value(arg) for arg in node["args"]]}
        return node

    def convert(node: Any) -> Any:
        if isinstance(node, list):
            items = [convert(item) for item in node]
            return node if all(a is b for a, b in zip(items, node, strict=True)) else items
        if not isinstance(node, Mapping):
            return node
        if node.get("op") in NUMERIC_EFFECTS and "fluent" in node:
            return {**node, "value": value(node["value"])}
        changed = {key: convert(item) for key, item in node.items()}
        return node if all(changed[k] is node[k] for k in node) else changed

    return cast(JSON, convert(document))


def durative_document(document: JSON) -> JSON:
    """El dominio con las condiciones de sus acciones durativas como las de PDDL:
    ``(between at start and at end φ)`` es φ al empezar, durante toda la acción y al acabar."""
    actions = document.get("durative_actions")
    if not actions:
        return document

    def convert(node: JSON) -> JSON:
        op = node["op"]
        if op == "between":
            loc = {"loc": node["loc"]} if "loc" in node else {}
            times = ("at-start", "over-all", "at-end")
            args = [{"op": time, "arg": node["arg"], **loc} for time in times]
            return {"op": "and", "args": args, **loc}
        if op == "and":
            return {**node, "args": [convert(arg) for arg in node["args"]]}
        if op == "forall":
            return {**node, "arg": convert(node["arg"])}
        return node

    converted = [
        {**action, "condition": convert(action["condition"])} if "condition" in action else action
        for action in actions
    ]
    return {**document, "durative_actions": converted}


def durative_variables(
    ctx: "_Context",
    signatures: Signatures,
    parameters: tuple[Parameter, ...],
    action: JSON,
    path: str,
    domain: Domain,
) -> tuple[JSON, dict[str, tuple[Parameter, ...]], tuple[str, ...]]:
    """La acción durativa con sus condiciones agrupadas por momento, y las variables que liga
    cada momento sin ser parámetros: las de objetos y las numéricas de ``bind``.

    Todavía no se admite que una de esas variables salga en otro momento, en la duración ni
    en los efectos: habría que recordar su valor."""
    if "condition" not in action:
        return action, {}, ()
    groups: dict[str, list[JSON]] = {}

    def split(node: JSON) -> None:
        if node["op"] == "and":
            for arg in node["args"]:
                split(arg)
        elif node["op"] in ("at-start", "over-all", "at-end"):
            groups.setdefault(node["op"], []).append(node["arg"])
        else:
            groups.setdefault("", []).append(node)  # forall: con sus propios momentos

    split(action["condition"])
    own = {p.name for p in parameters}
    objects: dict[str, tuple[Parameter, ...]] = {}
    numeric: list[str] = []
    seen: set[str] = set()
    for time, nodes in groups.items():
        if not time:
            continue
        collector = _Collector(signatures, own)
        for node in nodes:
            collector.formula(node, f"{path}.condition")
        free, numbers = resolve_variables(ctx, collector.free, domain)
        for name in (*(p.name for p in free), *numbers):
            if name in seen:
                node, where = collector.free.first[name]
                ctx.fail(
                    f"todavía no se admite usar '{name}' en dos momentos de una acción "
                    "durativa sin que sea un parámetro",
                    node,
                    where,
                    UnsupportedFeatureError,
                )
            seen.add(name)
        objects[time] = free
        numeric += numbers
    if seen:
        rest = _Collector(signatures, own, frozenset(seen))
        for constraint in action["duration"]:
            rest.expression(constraint["value"], f"{path}.duration", frozenset())
        if "effect" in action:
            rest.timed_effect(action["effect"], f"{path}.effect")
        for name in rest.free.order:
            if name in seen:
                node, where = rest.free.first[name]
                ctx.fail(
                    f"todavía no se admite que el efecto o la duración usen '{name}', que liga "
                    "la condición sin ser un parámetro de la acción",
                    node,
                    where,
                    UnsupportedFeatureError,
                )
    args: list[JSON] = [
        {"op": time, "arg": nodes[0] if len(nodes) == 1 else {"op": "and", "args": nodes}}
        for time, nodes in groups.items()
        if time
    ]
    condition = {"op": "and", "args": [*args, *groups.get("", [])]}
    return {**action, "condition": condition}, objects, tuple(numeric)


def when_variables(
    ctx: "_Context",
    signatures: Signatures,
    bound: set[str],
    condition: JSON,
    path: str,
    domain: Domain,
) -> tuple[tuple[Parameter, ...], tuple[str, ...]]:
    """Las variables propias de la condición de un ``when``: las que no están ligadas fuera.
    El efecto se aplica una vez por cada ligadura de la condición."""
    collector = _Collector(signatures, bound)
    collector.formula(condition, path)
    return resolve_variables(ctx, collector.free, domain)


def goal_variables(
    ctx: "_Context", signatures: Signatures, network: JSON, domain: Domain
) -> tuple[Parameter, ...]:
    """Las variables de la red objetivo, con el tipo de las tareas que las usan."""
    collector = _Collector(signatures, set())
    collector.network(network, "tasks_goal")
    objects, numeric = resolve_variables(ctx, collector.free, domain)
    if numeric:
        node, path = collector.free.first[numeric[0]]
        ctx.fail(
            f"todavía no se admite una variable numérica ('{numeric[0]}') en la red objetivo",
            node,
            path,
            UnsupportedFeatureError,
        )
    return objects


# --- Tareas, métodos y redes ------------------------------------------------------------------


class NetworkBuilder:
    """Convierte las tareas compuestas y las redes de tareas en el AST."""

    def __init__(self, ctx: "_Context", signatures: Signatures, domain: Domain) -> None:
        self.ctx = ctx
        self.signatures = signatures
        self.domain = domain

    def tasks(self, nodes: list[JSON], scope: "_Scope") -> tuple[CompoundTask, ...]:
        headers = self.signatures.tasks
        result = []
        for i, node in enumerate(nodes):
            path = f"tasks[{i}]"
            name = fold(node["name"])
            parameters = headers[name]
            task_scope = scope.bind(parameters)
            methods: list[Method] = []
            seen: set[str] = set()
            for j, method in enumerate(node["methods"]):
                method_path = f"{path}.methods[{j}]"
                method_name = fold(method["name"])
                if method_name in seen:
                    self.ctx.fail(
                        f"la tarea '{name}' tiene dos métodos '{method_name}'",
                        method,
                        method_path,
                    )
                seen.add(method_name)
                methods.append(self.method(method, method_path, parameters, task_scope))
            result.append(
                CompoundTask(
                    name,
                    parameters,
                    tuple(methods),
                    cut=bool(node.get("cut")),
                    random=bool(node.get("random")),
                )
            )
        return tuple(result)

    def method(
        self, node: JSON, path: str, parameters: tuple[Parameter, ...], scope: "_Scope"
    ) -> Method:
        variables, numeric = method_variables(
            self.ctx, self.signatures, parameters, node, path, self.domain
        )
        inner = scope.bind((*variables, *(Parameter(n, (NUMBER,)) for n in numeric)))
        precondition = self.ctx.condition(node.get("precondition"), f"{path}.precondition", inner)
        network = self.network(node["network"], f"{path}.network", inner)
        return Method(fold(node["name"]), variables, precondition, network, numeric)

    def network(
        self,
        node: JSON,
        path: str,
        scope: "_Scope",
        constraints: tuple[TimeConstraint, ...] = (),
    ) -> Network:
        """Una red. ``constraints`` son las de los bloques que la contienen: como en SIADEX,
        valen para cada tarea por separado, no para el bloque entero."""
        kind = node["kind"]
        immediate = bool(node.get("immediate"))
        if kind == "task":
            return replace(self.task_call(node, path, scope, immediate), constraints=constraints)
        if kind == "inline":
            condition = self.ctx.condition(node.get("condition"), f"{path}.condition", scope)
            effect = self.ctx.inline_effect(node.get("effect"), f"{path}.effect", scope)
            return Inline(condition, effect, cut=bool(node.get("cut")), immediate=immediate)
        own = tuple(
            TimeConstraint(
                item["variable"],
                item["comparator"],
                self.ctx.expression(item["value"], f"{path}.constraints[{i}].value", scope),
            )
            for i, item in enumerate(node.get("constraints", []))
        )
        children = tuple(
            self.network(child, f"{path}.children[{i}]", scope, (*constraints, *own))
            for i, child in enumerate(node["children"])
        )
        if kind == "sequence":
            return Sequence(children)
        if kind == "parallel":
            return Parallel(children)
        return Permutation(children)

    def task_call(self, node: JSON, path: str, scope: "_Scope", immediate: bool) -> TaskCall:
        name = fold(node["name"])
        parameters = self.signatures.task_parameters(name)
        if parameters is None:
            self.ctx.fail(f"tarea o acción '{name}' no declarada", node, path)
        args = node["args"]
        if len(args) != len(parameters):
            self.ctx.fail(
                f"'{name}' espera {len(parameters)} argumentos y recibe {len(args)}", node, path
            )
        terms = tuple(
            self.ctx.term(
                fold(arg["variable"] if isinstance(arg, Mapping) else arg), node, path, scope
            )
            for arg in args
        )
        self.ctx.check_argument_types(name, terms, parameters, scope, node, path)
        primitive = name not in self.signatures.tasks
        return TaskCall(name, terms, primitive=primitive, immediate=immediate)
