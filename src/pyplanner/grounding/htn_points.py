"""Los puntos de tiempo que una tarea HPDL guarda en funciones (``(assign (f) ?start)``).

Guardar un punto es guardar **una referencia**, no un número: si la acción se retrasa después, lo
que se ha sincronizado con ella se retrasa también (como en SIADEX). ``(f)`` es entonces un punto de
la línea temporal más un desplazamiento, y una restricción de una red que lo usa, como
``(>= ?start (+ (f) 5))``, es una arista entre dos puntos (ver
:mod:`pyplanner.grounding.htn_temporal`).

**Las funciones de puntos** son las que reciben ``?start`` o ``?end``, o el valor de otra de ellas.
Una expresión con ellas es un punto si es una sola, más o menos un número: la diferencia entre dos
puntos es una duración, que no cabe en una arista. Solo se pueden usar:

* en las restricciones de ``?start`` y ``?end`` de una red;
* en un ``assign`` sobre otra función de puntos, y desplazadas con ``increase`` y ``decrease``.

En otro sitio (una condición, una duración) habría que saber su valor al buscar: da un error de
«todavía no».

**Para el grounder**, ``?start`` y ``?end`` son dos funciones auxiliares sin argumentos
(:data:`POINTS`), que no son fijas. La búsqueda les da un valor en cada paso.
"""

from collections.abc import Iterable, Iterator
from dataclasses import fields, is_dataclass, replace
from typing import cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.numeric import Const, NumExpr, Var, apply_operation
from pyplanner.loader.ast import (
    START,
    Action,
    Arithmetic,
    Domain,
    DurationVar,
    DurativeEffect,
    DurativeWhen,
    Effect,
    Expression,
    FluentTerm,
    Function,
    NumericEffect,
    Problem,
    TimeConstraint,
    TimedEffect,
    TimePoint,
    When,
)

#: Las funciones auxiliares de ``?start`` y ``?end``.
START_POINT, END_POINT = "@start", "@end"
POINTS = frozenset({START_POINT, END_POINT})

#: Un punto de tiempo: un punto de la línea temporal (0 es el origen) y un desplazamiento.
PointRef = tuple[int, float]


def stored_points(domain: Domain, problem: Problem) -> tuple[Domain, Problem, frozenset[str]]:
    """El dominio y el problema con ``?start`` y ``?end`` como funciones, y las funciones de puntos
    (ninguna si no se guarda ninguno).

    Raises:
        UnsupportedFeatureError: si un punto se usa donde todavía no se admite.
    """
    nodes = (domain.actions, domain.durative_actions, domain.tasks, problem.tasks_goal)
    effects = [node for node in _nodes(nodes) if isinstance(node, NumericEffect)]
    if not any(isinstance(node, TimePoint) for node in _nodes(effects)):
        return domain, problem, frozenset()
    stored: set[str] = set()
    changed = True
    while changed:
        found = {e.fluent.function for e in effects if _names(e.value) & (stored | {""})}
        changed = not found <= stored
        stored |= found
    for effect in effects:
        _check_effect(effect, stored)
    for node in _nodes(nodes):
        if isinstance(node, (When, DurativeWhen)):
            for inner in _nodes(node):
                if isinstance(inner, NumericEffect) and inner.fluent.function in stored:
                    raise UnsupportedFeatureError(
                        f"todavía no se admite guardar un instante en {inner.fluent} dentro de un "
                        "when"
                    )
        elif (
            isinstance(node, TimeConstraint)
            and _names(node.value) & stored
            and (node.variable == "duration" or not _is_point(node.value, stored))
        ):
            raise UnsupportedFeatureError(
                f"todavía no se admite {node}: con una función que guarda un instante, solo se "
                "puede limitar ?start o ?end con ella, más o menos un número"
            )
    _check_elsewhere((nodes, problem.goal, domain.derived), stored)
    domain = replace(
        cast(Domain, _lowered(domain)),
        functions=(*domain.functions, Function(START_POINT), Function(END_POINT)),
    )
    return domain, cast(Problem, _lowered(problem)), frozenset(stored)


def _nodes(node: object) -> Iterator[object]:
    if isinstance(node, (tuple, list)):
        for item in node:
            yield from _nodes(item)
    elif is_dataclass(node) and not isinstance(node, type):
        yield node
        for item in fields(node):
            yield from _nodes(getattr(node, item.name))


def _names(expression: Expression) -> set[str]:
    """Las funciones de una expresión, y ``""`` si sale ``?start`` o ``?end``."""
    found = {node.function for node in _nodes(expression) if isinstance(node, FluentTerm)}
    return found | {"" for node in _nodes(expression) if isinstance(node, TimePoint)}


def _is_point(expression: Expression, stored: Iterable[str]) -> bool:
    """Si la expresión es un punto más o menos un número."""
    if isinstance(expression, TimePoint):
        return True
    if isinstance(expression, FluentTerm):
        return expression.function in stored
    if not isinstance(expression, Arithmetic):
        return False
    first, *others = expression.args
    if expression.op == "-":
        return bool(others) and _is_point(first, stored) and not _uses(others[0], stored)
    if expression.op == "+":
        points = [arg for arg in expression.args if _uses(arg, stored)]
        return len(points) == 1 and _is_point(points[0], stored)
    return False


def _uses(expression: Expression, stored: Iterable[str]) -> bool:
    return bool(_names(expression) & {"", *stored})


def _check_effect(effect: NumericEffect, stored: set[str]) -> None:
    if not _uses(effect.value, stored):
        if effect.fluent.function in stored and effect.op in ("scale-up", "scale-down"):
            raise UnsupportedFeatureError(
                f"todavía no se admite {effect}: {effect.fluent} guarda un instante"
            )
    elif effect.op != "assign" or not _is_point(effect.value, stored):
        raise UnsupportedFeatureError(
            f"todavía no se admite {effect}: de un instante solo se puede guardar él mismo, más o "
            "menos un número"
        )


def _check_elsewhere(node: object, stored: set[str]) -> None:
    """Da un error si una función de puntos se consulta donde no se puede."""
    if isinstance(node, (NumericEffect, TimeConstraint)):
        return
    if isinstance(node, FluentTerm) and node.function in stored:
        raise UnsupportedFeatureError(
            f"todavía no se admite consultar {node}, que guarda un instante, fuera de las "
            "restricciones de tiempo de una red"
        )
    if isinstance(node, (tuple, list)):
        for item in node:
            _check_elsewhere(item, stored)
    elif is_dataclass(node) and not isinstance(node, type):
        for item in fields(node):
            _check_elsewhere(getattr(node, item.name), stored)


def _lowered(node: object) -> object:
    """``node`` con ``?start`` y ``?end`` como funciones."""
    if isinstance(node, TimePoint):
        return FluentTerm(START_POINT if node.point == "start" else END_POINT)
    if isinstance(node, tuple):
        mapped = tuple(_lowered(item) for item in node)
        return node if all(a is b for a, b in zip(mapped, node, strict=True)) else mapped
    if is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for item in fields(node):
            value = getattr(node, item.name)
            new = _lowered(value) if item.init else value
            if new is not value:
                changes[item.name] = new
        return replace(node, **changes) if changes else node
    return node


def points_on_clock(domain: Domain, clock: str) -> Domain:
    """Con el tiempo discretizado (procesos y eventos), un instante guardado es el valor del reloj
    ``clock`` en ese paso, un número:

    * en una acción, ``?start`` y ``?end`` son el instante del paso;
    * en una acción durativa, al empezar, ``?end`` es el inicio más su duración (fija); al acabar,
      ``?start`` es el fin menos lo que ha durado;
    * en una inline, ``?start`` es el instante del método de su tarea compuesta, que la búsqueda le
      da (ver :mod:`pyplanner.grounding.htn_discrete`); su ``?end`` todavía no se admite: no se
      sabe hasta que acaba.
    """
    now = FluentTerm(clock)
    plus = Arithmetic("+", (now, DurationVar()))
    minus = Arithmetic("-", (now, DurationVar()))
    for node in _nodes(domain.tasks):
        if isinstance(node, FluentTerm) and node.function == END_POINT:
            raise UnsupportedFeatureError(
                "todavía no se admite ?end en una inline con procesos o eventos: el fin de la "
                "tarea compuesta no se sabe hasta que acaba"
            )
    actions = tuple(
        cast(Action, _mapped(action, {START_POINT: now, END_POINT: now}))
        for action in domain.actions
    )

    def timed(node: object) -> object:
        if isinstance(node, TimedEffect):
            mapping: dict[str, Expression] = (
                {START_POINT: now, END_POINT: plus}
                if node.time == START
                else {START_POINT: minus, END_POINT: now}
            )
            return replace(node, arg=cast(Effect, _mapped(node.arg, mapping)))
        if isinstance(node, tuple):
            mapped = tuple(timed(item) for item in node)
            return node if all(a is b for a, b in zip(mapped, node, strict=True)) else mapped
        if is_dataclass(node) and not isinstance(node, type):
            changes = {}
            for item in fields(node):
                value = getattr(node, item.name)
                new = timed(value) if item.init else value
                if new is not value:
                    changes[item.name] = new
            return replace(node, **changes) if changes else node
        return node

    durative = tuple(
        replace(action, effect=cast(DurativeEffect, timed(action.effect)))
        for action in domain.durative_actions
    )
    return replace(domain, actions=actions, durative_actions=durative)


def _mapped(node: object, mapping: dict[str, Expression]) -> object:
    """``node`` con las funciones de ``mapping`` cambiadas por su expresión."""
    if isinstance(node, FluentTerm) and node.function in mapping:
        return mapping[node.function]
    if isinstance(node, tuple):
        mapped = tuple(_mapped(item, mapping) for item in node)
        return node if all(a is b for a, b in zip(mapped, node, strict=True)) else mapped
    if is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for item in fields(node):
            value = getattr(node, item.name)
            new = _mapped(value, mapping) if item.init else value
            if new is not value:
                changes[item.name] = new
        return replace(node, **changes) if changes else node
    return node


# --- Con la tarea instanciada --------------------------------------------------------------------


def located(
    value: NumExpr, values: tuple[float | None, ...], points: dict[int, PointRef]
) -> PointRef | None:
    """El punto que es ``value`` (una expresión que ya se ha comprobado); ``None`` si no está
    definido. ``points``: el de cada variable que guarda uno; las demás, sin variables que
    guarden puntos, son un instante contado desde el origen."""
    if isinstance(value, Const):
        return 0, value.value
    if isinstance(value, Var):
        if value.key in points:
            return points[value.key]
        number = values[value.key]
        return None if number is None else (0, number)
    args = [located(arg, values, points) for arg in value.args]
    if any(arg is None for arg in args):
        return None
    found = cast("list[PointRef]", args)
    node = max((n for n, _ in found), default=0)
    amount = apply_operation(value.op, [amount for _, amount in found])
    return None if amount is None else (node, amount)


__all__ = ["END_POINT", "POINTS", "START_POINT", "PointRef", "located", "stored_points"]
