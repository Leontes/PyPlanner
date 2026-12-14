"""Los derivados con código Python de una tarea HPDL, como hechos fijos.

``(:derived (vecino ?x ?y) { … })``: el código recibe los argumentos ligados y, en lugar de cada
variable libre, una lista que rellena con sus valores (ver :mod:`pyplanner.hpdl.python`).

**Puros.** Se supone que lo que da solo depende de los argumentos, así que se calcula antes de
instanciar. Se mira cómo se consulta cada derivado: qué argumentos llegan ligados en cada sitio,
evaluando de izquierda a derecha como HPDL (ligados, los parámetros de la acción o de la tarea,
las constantes y las variables que ha ligado lo anterior: lo que va antes en la condición, la
precondición del método, lo que va antes en su red). Se le llama con cada una de esas formas,
para cada valor de los argumentos ligados, y lo que da son hechos del estado inicial, en el
orden en que salen: un corte se queda con el primero, como en SIADEX. El predicado deja de ser
derivado.

Los valores que da tienen que ser objetos declarados del tipo del argumento: crear objetos no se
admite.

Los que leen el estado (``siadex.get_lunifiers``) no son puros: los evalúa el control de la
búsqueda (:mod:`pyplanner.grounding.htn_control`), así que aquí solo se quitan de los derivados,
y se comprueba que no estén donde todavía no se admiten.
"""

from collections.abc import Container, Iterable, Iterator
from dataclasses import fields, is_dataclass, replace
from itertools import product

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.hpdl.python import PythonCode, PythonCodeError
from pyplanner.loader.ast import (
    And,
    Atom,
    Bind,
    Constant,
    Cut,
    Domain,
    DurativeAnd,
    DurativeForall,
    DurativeForallEffect,
    DurativeWhen,
    Equals,
    Exists,
    Forall,
    ForallEffect,
    Imply,
    Inline,
    Network,
    Not,
    Or,
    Parallel,
    Permutation,
    Preference,
    Problem,
    Sequence,
    SortBy,
    TaskCall,
    TimedCondition,
    TimedEffect,
    Variable,
    When,
)
from pyplanner.names import fold

#: Un argumento ligado a cualquier objeto (los libres son ``None``, y las constantes, su nombre).
ANY = ""
#: Una forma de consultar un derivado: su nombre y sus argumentos.
Pattern = tuple[str, tuple[str | None, ...]]
#: Las variables ligadas en un punto de una fórmula, según por dónde se haya llegado.
Bound = frozenset[str]


def derived_facts(domain: Domain, problem: Problem, code: PythonCode) -> tuple[Domain, Problem]:
    """El dominio sin los derivados con código, y el problema con sus hechos (ver el módulo).

    Raises:
        PythonCodeError: si el código falla o da algo que no es un objeto del tipo del argumento.
        UnsupportedFeatureError: si un predicado tiene reglas con código y sin él.
    """
    rules = {rule.predicate: rule for rule in domain.derived if rule.code is not None}
    if not rules:
        return domain, problem
    mixed = {rule.predicate for rule in domain.derived if rule.code is None} & rules.keys()
    if mixed:
        raise UnsupportedFeatureError(
            "todavía no se admite que un derivado tenga reglas con código y sin él: "
            f"{', '.join(sorted(mixed))}"
        )
    _check_reading(domain, problem, code.impure & rules.keys())
    patterns = _Patterns(frozenset(rules) - code.impure)
    patterns.collect(domain, problem)
    types = {o.name: o.types for o in (*domain.constants, *problem.objects)}
    order = list(problem.init_order)
    init = set(problem.init)
    for name, args in patterns.found:
        parameters = rules[name].parameters
        allowed = [
            frozenset(o for o, own in types.items() if domain.is_subtype(own, p.types))
            for p in parameters
        ]
        choices = [
            [o for o in types if o in objects] if arg == ANY else [arg]
            for arg, objects in zip(args, allowed, strict=True)
        ]
        for call in product(*choices):
            for values in code.call_derived(name, call):
                atom = Atom(
                    name,
                    tuple(
                        Constant(declared_object(value, types, objects, p.types, name))
                        for value, objects, p in zip(values, allowed, parameters, strict=True)
                    ),
                )
                if atom not in init:
                    init.add(atom)
                    order.append(atom)
    domain = replace(domain, derived=tuple(r for r in domain.derived if r.code is None))
    return domain, replace(problem, init=frozenset(init), init_order=tuple(order))


def declared_object(
    value: object,
    declared: Container[str],
    allowed: Container[str],
    of: tuple[str, ...],
    name: str,
) -> str:
    """El objeto que da el código del derivado ``name`` para un argumento de tipo ``of``, cuyos
    objetos son ``allowed``.

    Raises:
        PythonCodeError: si no es un objeto declarado (``declared``) de ese tipo.
    """
    found = fold(value) if isinstance(value, str) else None
    if found is None or found not in declared:
        raise PythonCodeError(
            f"el derivado '{name}' da {value!r}, que no es un objeto declarado (crear objetos no "
            "se admite)"
        )
    if found not in allowed:
        raise PythonCodeError(
            f"el derivado '{name}' da '{value}', que no es de tipo {' | '.join(of)}"
        )
    return found


def _check_reading(domain: Domain, problem: Problem, names: frozenset[str]) -> None:
    """Los derivados ``names``, que leen el estado, solo pueden estar en las precondiciones de
    las acciones y los métodos y en las condiciones de las inlines.

    Raises:
        UnsupportedFeatureError: si hay alguno en otro sitio.
    """
    if not names:
        return
    places: list[object] = [a.effect for a in domain.actions]
    places += [*domain.durative_actions, problem.goal]
    places += [r.condition for r in domain.derived if r.code is None]
    networks = [m.network for task in domain.tasks for m in task.methods]
    if problem.tasks_goal is not None:
        networks.append(problem.tasks_goal)
    places += [inline.effect for network in networks for inline in _inlines(network)]
    for node in _nodes(places):
        if isinstance(node, Atom) and node.predicate in names:
            raise UnsupportedFeatureError(
                f"todavía no se admite el derivado '{node.predicate}', que lee el estado "
                "(siadex.get_lunifiers), fuera de las precondiciones de las acciones y los "
                "métodos y de las condiciones de las inlines"
            )


def _inlines(network: Network) -> Iterator[Inline]:
    if isinstance(network, Inline):
        yield network
    elif isinstance(network, Sequence | Parallel | Permutation):
        for child in network.children:
            yield from _inlines(child)


def _nodes(node: object) -> Iterator[object]:
    if isinstance(node, tuple | list):
        for item in node:
            yield from _nodes(item)
    elif is_dataclass(node) and not isinstance(node, type):
        yield node
        for item in fields(node):
            yield from _nodes(getattr(node, item.name))


class _Patterns:
    """Las formas en que se consultan los derivados ``names`` (ver el módulo), en ``found``."""

    def __init__(self, names: frozenset[str]) -> None:
        self.names = names
        #: Un conjunto con orden, para que el resultado no dependa de nada más.
        self.found: dict[Pattern, None] = {}

    def collect(self, domain: Domain, problem: Problem) -> None:
        for action in domain.actions:
            bound = frozenset(p.name for p in action.parameters)
            self.formula(action.precondition, {bound})
            self.effect(action.effect, bound)
        for durative in domain.durative_actions:
            bound = frozenset(p.name for p in durative.parameters)
            self.formula(durative.condition, {bound})
            self.effect(durative.effect, bound)
        for rule in domain.derived:
            if rule.code is None:
                self.formula(rule.condition, {frozenset(p.name for p in rule.parameters)})
        for task in domain.tasks:
            parameters = frozenset(p.name for p in task.parameters)
            for method in task.methods:
                self.network(method.network, self.formula(method.precondition, {parameters}))
        if problem.tasks_goal is not None:
            self.network(problem.tasks_goal, {frozenset()})
        self.formula(problem.goal, {frozenset()})

    def formula(self, node: object, states: set[Bound]) -> set[Bound]:
        """Anota las consultas de ``node`` llegando con las variables ligadas de cada uno de
        ``states``, y devuelve las que quedan ligadas después."""
        return {after for bound in states for after in self._formula(node, bound)}

    def _formula(self, node: object, bound: Bound) -> set[Bound]:
        if isinstance(node, Atom):
            if node.predicate in self.names:
                self.found[node.predicate, tuple(_argument(arg, bound) for arg in node.args)] = None
            return {bound | _variables(node.args)}
        if isinstance(node, And | DurativeAnd):
            states = {bound}
            for arg in node.args:
                states = self.formula(arg, states)
            return states
        if isinstance(node, Or):
            return set().union(*(self._formula(arg, bound) for arg in node.args))
        if isinstance(node, Not):
            self._formula(node.arg, bound)
            return {bound}
        if isinstance(node, Imply):  # (or (not izquierda) derecha)
            self._formula(node.left, bound)
            return {bound} | self._formula(node.right, bound)
        if isinstance(node, Exists):
            self._formula(node.arg, bound - {p.name for p in node.parameters})
            return {bound}
        if isinstance(node, Forall | DurativeForall):
            self._formula(node.arg, bound | {p.name for p in node.parameters})
            return {bound}
        if isinstance(node, Cut | SortBy | Preference | TimedCondition):
            return self._formula(node.arg, bound)
        if isinstance(node, Bind):
            return {bound | {node.variable.name}}
        if isinstance(node, Equals):
            return {bound | _variables((node.left, node.right))}
        return {bound}

    def effect(self, node: object, bound: Bound) -> None:
        """Anota las consultas de las condiciones de los ``when`` de un efecto."""
        if isinstance(node, When | DurativeWhen):
            for after in self._formula(node.condition, bound):
                self.effect(node.arg, after)
        elif isinstance(node, And | DurativeAnd):
            for arg in node.args:
                self.effect(arg, bound)
        elif isinstance(node, ForallEffect | DurativeForallEffect):
            self.effect(node.arg, bound | {p.name for p in node.parameters})
        elif isinstance(node, TimedEffect):
            self.effect(node.arg, bound)

    def network(self, node: Network, states: set[Bound]) -> set[Bound]:
        """Como :meth:`formula`, en una red: lo que va antes liga lo que va después."""
        if isinstance(node, TaskCall):
            return {bound | _variables(node.args) for bound in states}
        if isinstance(node, Inline):
            after = self.formula(node.condition, states)
            for bound in after:
                self.effect(node.effect, bound)
            return after
        if isinstance(node, Permutation):
            for child in node.children:  # también por si va primera
                self.network(child, states)
        for child in node.children:
            states = self.network(child, states)
        return states


def _argument(arg: object, bound: Bound) -> str | None:
    if isinstance(arg, Variable):
        return ANY if arg.name in bound else None
    assert isinstance(arg, Constant)
    return arg.name


def _variables(args: Iterable[object]) -> Bound:
    return frozenset(arg.name for arg in args if isinstance(arg, Variable))


__all__ = ["declared_object", "derived_facts"]
