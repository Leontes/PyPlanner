"""Requisitos de HPDL y su modo estricto.

HPDL tiene sus propios requisitos (manual de HTN-PDDL 1.1, sección 17), con nombres distintos de
los de PDDL en lo numérico (``:fluents``) y con dos nuevos: ``:metatags`` y ``:htn-expansion``.
PyPlanner añade los de PDDL+ para los procesos y los eventos, que el manual no tiene: ``:time`` y
``:continuous-effects``.
Como en PDDL (:mod:`pyplanner.requirements`), toda construcción usada tiene que tener su
requisito declarado:

* sección ``:types`` o listas con tipos, y variables con tipo en un literal → ``:typing``;
* ``(not <átomo>)`` (también de ``=`` o de una comparación) → ``:negative-preconditions``;
* ``(not <fórmula compuesta>)``, ``or`` e ``imply`` → ``:disjunctive-preconditions``;
* ``exists`` → ``:existential-preconditions``; ``forall`` en una fórmula →
  ``:universal-preconditions``;
* ``=`` y ``!=`` entre objetos → ``:equality``;
* ``forall`` y ``when`` en un efecto → ``:conditional-effects``;
* funciones, comparaciones, efectos numéricos, valores iniciales y ``bind`` de un número →
  ``:fluents``;
* acciones durativas → ``:durative-actions``;
* procesos y eventos → ``:time``. Sus efectos continuos necesitan además ``:fluents``, como
  cualquier efecto numérico.

Los efectos continuos de una acción durativa (``increase``/``decrease`` con ``#t``) no necesitan
nada más que ``:durative-actions``, como hasta ahora en HPDL; ``:continuous-effects`` se admite
(lo traen los dominios que vienen de PDDL+), pero no se exige.
* ``:derived`` → ``:derived-predicates``;
* literales temporizados en ``:init`` (``at`` y ``between``) → ``:timed-initial-literals``;
* ``:meta`` → ``:metatags``;
* tareas compuestas y la red objetivo → ``:htn-expansion``.

``:strips`` se supone siempre. ``:adl`` implica ``:strips``, ``:typing``,
``:negative-preconditions``, ``:disjunctive-preconditions``, ``:equality``,
``:quantified-preconditions`` y ``:conditional-effects``; ``:quantified-preconditions``
implica ``:existential-preconditions`` y ``:universal-preconditions``; y, a diferencia de PDDL,
``:durative-actions`` implica ``:fluents``.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from pyplanner.requirements import RequirementUse

#: Los requisitos de HPDL (manual de HTN-PDDL 1.1, sección 17, con la grafía de SIADEX).
HPDL_REQUIREMENTS: frozenset[str] = frozenset(
    {
        ":strips",
        ":typing",
        ":negative-preconditions",
        ":disjunctive-preconditions",
        ":equality",
        ":existential-preconditions",
        ":universal-preconditions",
        ":quantified-preconditions",
        ":conditional-effects",
        ":fluents",
        ":adl",
        ":durative-actions",
        ":derived-predicates",
        ":timed-initial-literals",
        ":metatags",
        ":htn-expansion",
        # De PDDL+ (no están en el manual): procesos, eventos y efectos continuos.
        ":time",
        ":continuous-effects",
    }
)

#: Lo que implica cada requisito de HPDL.
HPDL_EXPANSIONS: dict[str, frozenset[str]] = {
    ":adl": frozenset(
        {
            ":strips",
            ":typing",
            ":negative-preconditions",
            ":disjunctive-preconditions",
            ":equality",
            ":quantified-preconditions",
            ":conditional-effects",
        }
    ),
    ":quantified-preconditions": frozenset(
        {":existential-preconditions", ":universal-preconditions"}
    ),
    ":durative-actions": frozenset({":fluents"}),
}

_NUMERIC_EFFECTS = ("increase", "decrease", "assign", "scale-up", "scale-down")


def expand_hpdl(requirements: Iterable[str]) -> frozenset[str]:
    """Los requisitos declarados, ``:strips`` y todos los que implican."""
    result: set[str] = set()
    pending = [":strips", *requirements]
    while pending:
        requirement = pending.pop()
        if requirement not in result:
            result.add(requirement)
            pending.extend(HPDL_EXPANSIONS.get(requirement, ()))
    return frozenset(result)


def first_undeclared_hpdl(
    document: Mapping[str, Any], declared: Iterable[str]
) -> RequirementUse | None:
    """La primera construcción de un documento HPDL cuyo requisito no está en ``declared``."""
    expanded = expand_hpdl(declared)
    for use in hpdl_requirement_uses(document):
        if use.requirement not in expanded:
            return use
    return None


def hpdl_requirement_uses(document: Mapping[str, Any]) -> Iterator[RequirementUse]:
    """Cada construcción de un documento HPDL que necesita un requisito, en orden."""
    if document.get("types"):
        yield RequirementUse(":typing", "la sección :types", "types", _loc(document["types"][0]))
    for key in ("constants", "objects"):
        yield from _typed(document.get(key, []), key)
    for i, predicate in enumerate(document.get("predicates", [])):
        yield from _typed(predicate.get("parameters", []), f"predicates[{i}].parameters")
    for i, function in enumerate(document.get("functions", [])):
        path = f"functions[{i}]"
        yield RequirementUse(":fluents", "la sección :functions", path, _loc(function))
        yield from _typed(function.get("parameters", []), f"{path}.parameters")
    for i, rule in enumerate(document.get("derived", [])):
        path = f"derived[{i}]"
        yield RequirementUse(":derived-predicates", "un predicado derivado", path, _loc(rule))
        yield from _typed(rule.get("parameters", []), f"{path}.parameters")
        if "condition" in rule:
            yield from _formula(rule["condition"], f"{path}.condition")
    for i, action in enumerate(document.get("actions", [])):
        path = f"actions[{i}]"
        yield from _meta(action, path)
        yield from _typed(action.get("parameters", []), f"{path}.parameters")
        if "precondition" in action:
            yield from _formula(action["precondition"], f"{path}.precondition")
        if "effect" in action:
            yield from _effect(action["effect"], f"{path}.effect")
    for i, action in enumerate(document.get("durative_actions", [])):
        path = f"durative_actions[{i}]"
        yield RequirementUse(":durative-actions", "una acción durativa", path, _loc(action))
        yield from _meta(action, path)
        yield from _typed(action.get("parameters", []), f"{path}.parameters")
    for key, kind in (("processes", "un proceso"), ("events", "un evento")):
        for i, happening in enumerate(document.get(key, [])):
            path = f"{key}[{i}]"
            yield RequirementUse(":time", kind, path, _loc(happening))
            yield from _typed(happening.get("parameters", []), f"{path}.parameters")
            if "precondition" in happening:
                yield from _formula(happening["precondition"], f"{path}.precondition")
            if "effect" in happening:
                yield from _effect(happening["effect"], f"{path}.effect")
    for i, task in enumerate(document.get("tasks", [])):
        path = f"tasks[{i}]"
        yield RequirementUse(":htn-expansion", "una tarea compuesta", path, _loc(task))
        yield from _meta(task, path)
        yield from _typed(task.get("parameters", []), f"{path}.parameters")
        for j, method in enumerate(task["methods"]):
            method_path = f"{path}.methods[{j}]"
            yield from _meta(method, method_path)
            if "precondition" in method:
                yield from _formula(method["precondition"], f"{method_path}.precondition")
            yield from _network(method["network"], f"{method_path}.network")
    for i, element in enumerate(document.get("init", [])):
        path = f"init[{i}]"
        if element["op"] == "=":
            yield RequirementUse(":fluents", "un valor inicial", path, _loc(element))
        elif element["op"] in ("at", "between"):
            yield RequirementUse(
                ":timed-initial-literals", "un literal inicial temporizado", path, _loc(element)
            )
    if "tasks_goal" in document:
        yield RequirementUse(
            ":htn-expansion", "la red objetivo", "tasks_goal", _loc(document["tasks_goal"])
        )
        if "tasks_goal_meta" in document:
            yield RequirementUse(":metatags", "un :meta", "tasks_goal_meta", None)
        yield from _network(document["tasks_goal"], "tasks_goal")
    if "goal" in document:
        yield from _formula(document["goal"], "goal")


def _loc(node: Any) -> Mapping[str, int] | None:
    return node.get("loc") if isinstance(node, Mapping) else None


def _typed(items: list[Mapping[str, Any]], path: str) -> Iterator[RequirementUse]:
    for i, item in enumerate(items):
        if "type" in item:
            yield RequirementUse(":typing", "un tipo", f"{path}[{i}]", _loc(item))


def _meta(node: Mapping[str, Any], path: str) -> Iterator[RequirementUse]:
    if "meta" in node:
        yield RequirementUse(":metatags", "un :meta", f"{path}.meta", _loc(node))


def _arguments(args: list[Any], path: str, loc: Any) -> Iterator[RequirementUse]:
    for arg in args:
        if isinstance(arg, Mapping) and "variable" in arg:
            yield RequirementUse(":typing", "una variable con tipo", path, loc)


def _formula(node: Mapping[str, Any], path: str) -> Iterator[RequirementUse]:
    op = node["op"]
    loc = _loc(node)
    if op == "atom":
        yield from _arguments(node["args"], path, loc)
    elif op in ("=", "!="):
        yield RequirementUse(":equality", f"'{op}' en una fórmula", path, loc)
    elif op == "compare":
        yield RequirementUse(":fluents", "una comparación numérica", path, loc)
    elif op == "not":
        if node["arg"]["op"] in ("atom", "=", "!=", "compare"):
            yield RequirementUse(":negative-preconditions", "'not' en una fórmula", path, loc)
        else:
            yield RequirementUse(
                ":disjunctive-preconditions", "'not' sobre una fórmula compuesta", path, loc
            )
        yield from _formula(node["arg"], f"{path}.arg")
    elif op in ("or", "imply"):
        yield RequirementUse(":disjunctive-preconditions", f"'{op}' en una fórmula", path, loc)
    elif op == "exists":
        yield RequirementUse(":existential-preconditions", "'exists' en una fórmula", path, loc)
    elif op == "forall":
        yield RequirementUse(":universal-preconditions", "'forall' en una fórmula", path, loc)
    elif op == "bind" and isinstance(node["value"], Mapping):
        yield RequirementUse(":fluents", "'bind' de un número", path, loc)
    if op in ("exists", "forall"):
        yield from _typed(node["parameters"], f"{path}.parameters")
        yield from _formula(node["arg"], f"{path}.arg")
    elif op in ("cut", "sortby"):
        yield from _formula(node["arg"], f"{path}.arg")
    elif op in ("and", "or", "imply"):
        for i, arg in enumerate(node["args"]):
            yield from _formula(arg, f"{path}.args[{i}]")
    elif op == "print":
        for i, arg in enumerate(node["args"]):
            if isinstance(arg, Mapping) and "op" in arg:
                yield from _formula(arg, f"{path}.args[{i}]")


def _effect(node: Mapping[str, Any], path: str) -> Iterator[RequirementUse]:
    op = node["op"]
    if op == "and":
        for i, arg in enumerate(node["args"]):
            yield from _effect(arg, f"{path}.args[{i}]")
    elif op == "forall":
        yield RequirementUse(":conditional-effects", "'forall' en un efecto", path, _loc(node))
        yield from _typed(node["parameters"], f"{path}.parameters")
        yield from _effect(node["arg"], f"{path}.arg")
    elif op == "when":
        yield RequirementUse(":conditional-effects", "'when' en un efecto", path, _loc(node))
        yield from _formula(node["condition"], f"{path}.condition")
        yield from _effect(node["arg"], f"{path}.arg")
    elif op in _NUMERIC_EFFECTS:
        yield RequirementUse(":fluents", f"'{op}' en un efecto", path, _loc(node))


def _network(node: Mapping[str, Any], path: str) -> Iterator[RequirementUse]:
    kind = node["kind"]
    if kind == "task":
        yield from _arguments(node["args"], path, _loc(node))
    elif kind == "inline":
        if "condition" in node:
            yield from _formula(node["condition"], f"{path}.condition")
        if "effect" in node:
            yield from _effect(node["effect"], f"{path}.effect")
    elif kind == "achieve":
        yield from _formula(node["condition"], f"{path}.condition")
    else:
        for i, child in enumerate(node["children"]):
            yield from _network(child, f"{path}.children[{i}]")
