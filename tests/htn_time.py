"""Comprobador independiente de planes HPDL con tiempo.

No usa el grounding, la búsqueda ni la línea temporal: parte del AST y del plan escrito (los
instantes, las duraciones y la descomposición) y busca un orden de sus sucesos que sea válido.

* **Sucesos:** el inicio y el fin de cada acción durativa y cada acción sin duración, en su
  instante, y la aplicación de cada método, que no lo tiene: va donde haga falta, pero antes que
  sus tareas y detrás de lo que precede a la suya.
* **Red:** en ``( )``, todo lo de un elemento va antes que todo lo del siguiente; ``[ ]`` y
  ``< >`` no ordenan nada.
* **Estado:** las condiciones se miran justo antes de cada suceso, y las ``over all``, en todos
  los estados que hay entre el inicio y el fin de su acción. Los sucesos de un mismo instante
  pueden ir en cualquier orden.
* **Una acción no se solapa consigo misma** (con los mismos argumentos), como en PDDL 2.1.
* **Restricciones de tiempo:** una tarea compuesta es un intervalo, desde su método, que contiene
  a sus subtareas; lo que va detrás en ``( )`` espera a su fin. Tiene que haber unos instantes
  para los métodos y los fines de las compuestas que lo cumplan todo.
* **Tareas inmediatas:** empiezan justo cuando acaba lo anterior (si es un bloque, todo lo último
  de él a la vez; si sus restricciones lo alargan, el intervalo), y entre medias no va nada. En
  ``[ ]`` no les toca hasta que ha empezado todo lo de los elementos anteriores.

* **Ventanas y literales temporizados:** sucesos que abren y cierran el hecho en su instante. Un
  hecho es cierto si lo ha hecho cierto el estado inicial o una acción, o si está abierta su
  ventana (``p@``); una acción que lo borra lo borra de los dos sitios.

Admite lo que usan las pruebas: sin cortes, efectos condicionales ni inlines que hagan algo.
"""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise, permutations, product
from typing import Any

from pyplanner.loader.ast import (
    And,
    Atom,
    Comparison,
    Constant,
    Domain,
    DurativeAnd,
    Equals,
    Exists,
    FluentTerm,
    Forall,
    Imply,
    Inline,
    Not,
    Number,
    NumericEffect,
    Or,
    Parallel,
    Problem,
    Sequence,
    TaskCall,
    TimedCondition,
    TimedEffect,
    TypeTest,
)

Binding = Mapping[str, str]
Fact = tuple[str, tuple[str, ...]]
World = tuple[frozenset[Fact], frozenset[tuple[Fact, float]]]

TOLERANCE = 1e-6


@dataclass(frozen=True)
class Step:
    """Una acción del plan (``duration`` ``None`` si no tiene duración)."""

    ident: int
    name: str
    args: tuple[str, ...]
    time: float
    duration: float | None


@dataclass(frozen=True)
class Node:
    """Una tarea compuesta del plan y las tareas en que se descompone."""

    ident: int
    name: str
    args: tuple[str, ...]
    method: str
    subtasks: tuple[int, ...]


@dataclass
class Event:
    time: float | None
    condition: list[tuple[Any, Binding]] = field(default_factory=list)
    effect: list[tuple[Any, Binding]] = field(default_factory=list)
    before: set[int] = field(default_factory=set)
    #: La acción durativa que empieza.
    starts: tuple[str, tuple[str, ...]] | None = None
    #: La tarea que empieza con él.
    opens: int = -1
    #: El hecho que cambia solo, y si se añade.
    change: tuple[Fact, bool] | None = None


class Checker:
    def __init__(self, domain: Domain, problem: Problem, horizon: float = 30.0) -> None:
        """``horizon``: hasta cuándo se miran las ventanas periódicas."""
        self.domain = domain
        self.problem = problem
        self.objects = [(o.name, o.types) for o in (*domain.constants, *problem.objects)]
        self.actions = {a.name: a for a in domain.actions}
        self.durative = {a.name: a for a in domain.durative_actions}
        self.tasks = {t.name: t for t in domain.tasks}
        facts = frozenset((a.predicate, _args(a.args, {})) for a in problem.init)
        values = frozenset(((t.function, _args(t.args, {})), v) for t, v in problem.values)
        #: Lo que cambia solo: cuándo, qué hecho y si se añade.
        self.changes: list[tuple[float, Fact, bool]] = [
            (item.time, (item.atom.predicate, _args(item.atom.args, {})), item.positive)
            for item in problem.timed_literals
        ]
        for fact, spans in _open_spans(problem, horizon).items():
            for start, end in spans:
                if start > 0:
                    self.changes.append((start, fact, True))
                else:
                    facts |= {fact}
                self.changes.append((end, fact, False))
        self.init: World = (facts, values)

    # --- Fórmulas y efectos -------------------------------------------------------------------

    def of_type(self, types: tuple[str, ...]) -> list[str]:
        return [name for name, own in self.objects if self.domain.is_subtype(own, types)]

    def bindings(self, parameters: Any, binding: Binding) -> Iterator[Binding]:
        names = [p.name for p in parameters]
        for values in product(*(self.of_type(p.types) for p in parameters)):
            yield {**binding, **dict(zip(names, values, strict=True))}

    def value(self, node: Any, binding: Binding, world: World) -> float:
        if isinstance(node, Number):
            return node.value
        if isinstance(node, FluentTerm):
            return dict(world[1])[(node.function, _args(node.args, binding))]
        numbers = [self.value(arg, binding, world) for arg in node.args]
        if node.op == "-" and len(numbers) == 1:
            return -numbers[0]
        total = numbers[0]
        for number in numbers[1:]:
            total = {
                "+": total + number,
                "-": total - number,
                "*": total * number,
                "/": total / (number or 1.0),
            }[node.op]
        return total

    def holds(self, node: Any, binding: Binding, world: World) -> bool:
        if isinstance(node, Atom):
            args = _args(node.args, binding)
            return (node.predicate, args) in world[0] or (node.predicate + "@", args) in world[0]
        if isinstance(node, And):
            return all(self.holds(arg, binding, world) for arg in node.args)
        if isinstance(node, Or):
            return any(self.holds(arg, binding, world) for arg in node.args)
        if isinstance(node, Not):
            return not self.holds(node.arg, binding, world)
        if isinstance(node, Imply):
            return not self.holds(node.left, binding, world) or self.holds(
                node.right, binding, world
            )
        if isinstance(node, (Exists, Forall)):
            check = any if isinstance(node, Exists) else all
            return check(
                self.holds(node.arg, inner, world)
                for inner in self.bindings(node.parameters, binding)
            )
        if isinstance(node, Equals):
            left, right = _args((node.left, node.right), binding)
            return left == right
        if isinstance(node, TypeTest):
            return _args((node.term,), binding)[0] in self.of_type(node.types)
        assert isinstance(node, Comparison), node
        a, b = self.value(node.left, binding, world), self.value(node.right, binding, world)
        return {"=": a == b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[node.comparator]

    def apply(self, effects: list[tuple[Any, Binding]], world: World) -> World:
        added: set[Fact] = set()
        deleted: set[Fact] = set()
        values = dict(world[1])
        for effect, binding in effects:
            for item in _flat(effect):
                if isinstance(item, Atom):
                    added.add((item.predicate, _args(item.args, binding)))
                elif isinstance(item, Not):
                    assert isinstance(item.arg, Atom)
                    args = _args(item.arg.args, binding)
                    deleted |= {(item.arg.predicate, args), (item.arg.predicate + "@", args)}
                else:
                    assert isinstance(item, NumericEffect)
                    key = (item.fluent.function, _args(item.fluent.args, binding))
                    amount = self.value(item.value, binding, world)
                    sign = {"increase": 1, "decrease": -1}.get(item.op)
                    values[key] = amount if sign is None else values[key] + sign * amount
        return (world[0] - deleted) | added, frozenset(values.items())

    # --- El plan ------------------------------------------------------------------------------

    def check(self, steps: list[Step], nodes: list[Node], root: tuple[int, ...]) -> bool:
        """``True`` si el plan es válido."""
        events: list[Event] = []
        invariants: dict[int, list[tuple[Any, Binding]]] = {}
        durations: list[tuple[Any, Binding, float, int]] = []
        inside: dict[int, set[int]] = {}  # los sucesos de cada tarea
        by_ident = {node.ident: node for node in nodes}
        for step in steps:
            if step.duration is None:
                action = self.actions[step.name]
                binding = _bound(action.parameters, step.args)
                events.append(
                    Event(step.time, [(action.precondition, binding)], [(action.effect, binding)])
                )
                events[-1].opens = step.ident
                inside[step.ident] = {len(events) - 1}
                continue
            durative = self.durative[step.name]
            binding = _bound(durative.parameters, step.args)
            start, end = Event(step.time), Event(step.time + step.duration)
            start.starts = (step.name, step.args)
            start.opens = step.ident
            end.before = {len(events)}
            invariants[len(events)] = []
            for item in _flat(durative.condition):
                assert isinstance(item, TimedCondition)
                {"start": start.condition, "end": end.condition, "all": invariants[len(events)]}[
                    item.time
                ].append((item.arg, binding))
            for item in _flat(durative.effect):
                assert isinstance(item, TimedEffect)
                (start if item.time == "start" else end).effect.append((item.arg, binding))
            durations += [
                (constraint, binding, step.duration, len(events))
                for constraint in durative.duration
            ]
            inside[step.ident] = {len(events), len(events) + 1}
            events += [start, end]

        shown: dict[int, tuple[str, tuple[str, ...]]] = {s.ident: (s.name, s.args) for s in steps}
        shown |= {n.ident: (n.name, n.args) for n in nodes}
        placed: list[int] = []

        def descend(ident: int) -> set[int]:
            if ident not in inside:
                node = by_ident[ident]
                events.append(Event(None, opens=ident))
                point = len(events) - 1
                found = {point}
                for child in node.subtasks:
                    found |= descend(child)
                for other in found - {point}:
                    events[other].before.add(point)
                inside[ident] = found
                placed.append(ident)
            return inside[ident]

        for ident in root:
            descend(ident)
        first = len(events)
        events += [Event(time, change=(fact, added)) for time, fact, added in self.changes]
        for closing in events[first:]:
            # Una ventana de un solo instante se abre y se cierra, y dos que se tocan son una.
            closing.before.update(
                i for i in range(first, len(events)) if _reopens(closing, events[i])
            )
        point_of = {ident: min(inside[ident] - _below(by_ident, inside, ident)) for ident in placed}
        assert self.problem.tasks_goal is not None
        choices: list[list[tuple[Any, Binding, tuple[int, ...], Any, int]]] = []
        for children, network, binding, precondition, parent, free in [
            (root, self.problem.tasks_goal, {}, And(), -1, self.problem.goal_variables),
            *(
                (
                    node.subtasks,
                    method.network,
                    _bound(self.tasks[node.name].parameters, node.args),
                    method.precondition,
                    node.ident,
                    method.variables,
                )
                for node in nodes
                for method in self.tasks[node.name].methods
                if method.name == node.method
            ),
        ]:
            options: list[tuple[Any, Binding, tuple[int, ...], Any, int]] = []
            for full in self.bindings(free, binding):
                for order in permutations(children):
                    if _matches(network, order, full, shown):
                        options.append((network, full, order, precondition, parent))
            choices.append(options)
        return any(
            self._valid(events, invariants, durations, inside, point_of, choice)
            for choice in product(*choices)
        )

    def _valid(
        self, events: Any, invariants: Any, durations: Any, inside: Any, points: Any, choice: Any
    ) -> bool:
        before = [set(event.before) for event in events]
        conditions = [list(event.condition) for event in events]
        for network, binding, order, precondition, parent in choice:
            for first, second in _precedences(network, list(order)):
                for a in inside[first]:
                    for b in inside[second]:
                        before[b].add(a)
            if parent >= 0:
                conditions[points[parent]].append((precondition, binding))
        times = _Times(self, events, inside, points, choice)
        if not times.possible(()):
            return False
        count = len(events)
        seen: set[Any] = set()

        own = sum(1 << i for i, event in enumerate(events) if event.change is None)

        def search(done: int, world: World, path: tuple[int, ...]) -> bool:
            if done & own == own and self.holds(self.problem.goal, {}, world):
                return times.possible(path)
            # Si nada depende de los instantes libres, el orden de los pasos anteriores da igual.
            key = (done, world, _placed(events, path) if times.free else ())
            if key in seen:
                return False
            seen.add(key)
            pending = [i for i in range(count) if not done >> i & 1]
            now = min(
                (events[i].time for i in pending if events[i].time is not None), default=math.inf
            )
            ready = [i for i in pending if all(done >> j & 1 for j in before[i])]
            urgent = [
                i
                for i in ready
                if events[i].opens in times.immediate
                and all(done >> j & 1 for j in times.immediate[events[i].opens])
            ]
            alone = [i for i in ready if events[i].change is not None]
            for i in [*(urgent or ready), *(alone if urgent else [])]:
                event = events[i]
                if event.time is not None and event.time > now + TOLERANCE:
                    continue
                if event.change is not None:
                    fact, added = event.change
                    facts = world[0] | {fact} if added else world[0] - {fact}
                    running = _running(invariants, done)
                    if all(
                        self.holds(c, b, (facts, world[1]))
                        for k in running
                        for c, b in invariants[k]
                    ) and search(done | 1 << i, (facts, world[1]), (*path, i)):
                        return True
                    continue
                if not all(self.holds(c, b, world) for c, b in conditions[i]):
                    continue
                if event.starts is not None and any(
                    events[k].starts == event.starts and done >> k & 1 and not done >> (k + 1) & 1
                    for k in invariants
                ):
                    continue
                if not all(
                    _satisfies(c.comparator, length, self.value(c.value, b, world))
                    for c, b, length, start in durations
                    if start == i
                ):
                    continue
                after = self.apply(event.effect, world)
                now_done = done | 1 << i
                running = _running(invariants, now_done)
                if all(self.holds(c, b, after) for k in running for c, b in invariants[k]) and (
                    search(now_done, after, (*path, i))
                ):
                    return True
            return False

        return search(0, self.init, ())


def _placed(events: Any, path: tuple[int, ...]) -> tuple[Any, ...]:
    """Entre qué instantes ha ido cada método: lo único del camino que cuenta después."""
    found: list[Any] = []
    for i in path:
        item = i if events[i].time is None else (events[i].time,)
        if not found or found[-1] != item:
            found.append(item)
    return tuple(found)


def _reopens(closing: Event, opening: Event) -> bool:
    """Si, en el instante en que un hecho se cierra, también se abre, por su ventana o por otra
    (``p@``) o un literal (``p``)."""
    assert closing.change is not None and opening.change is not None
    (closed, args), added = closing.change
    (opened, others), adds = opening.change
    same = closed.removesuffix("@") == opened.removesuffix("@") and args == others
    return same and closing.time == opening.time and adds and not added


def _running(invariants: Any, done: int) -> list[int]:
    """Las acciones durativas en curso (por su suceso de inicio)."""
    return [k for k in invariants if done >> k & 1 and not done >> (k + 1) & 1]


def _open_spans(problem: Problem, horizon: float) -> dict[Fact, list[tuple[float, float]]]:
    """Cuándo está abierta cada ventana, con las que se tocan unidas. Se repiten hasta
    ``horizon`` o, si es antes, hasta el horizonte del problema."""
    if problem.calendar.horizon is not None:
        horizon = min(horizon, problem.calendar.horizon)
    found: dict[Fact, list[tuple[float, float]]] = {}
    for window in problem.windows:
        fact = (window.atom.predicate + "@", _args(window.atom.args, {}))
        start, end = window.start, window.end
        while start <= horizon:
            found.setdefault(fact, []).append((start, end))
            if window.every is None:
                break
            step = max(end - start + window.every, 1.0)
            start, end = start + step, end + step
    merged: dict[Fact, list[tuple[float, float]]] = {}
    for fact, spans in found.items():
        joined: list[tuple[float, float]] = []
        for start, end in sorted(spans):
            if joined and start <= joined[-1][1]:
                joined[-1] = (joined[-1][0], max(joined[-1][1], end))
            else:
                joined.append((start, end))
        merged[fact] = joined
    return merged


class _Times:
    """Los instantes que el plan no dice (los de los métodos y los fines de las tareas
    compuestas) y lo que les piden la red, las restricciones de tiempo y ``!``."""

    def __init__(
        self, checker: Checker, events: Any, inside: Any, points: Any, choice: Any
    ) -> None:
        #: Desigualdades ``t_b ≥ t_a + w`` entre los sucesos (por su posición), los fines de las
        #: tareas compuestas (``("fin", tarea)``) y el principio del plan (``"origen"``).
        self.bounds: list[tuple[Any, Any, float]] = []
        #: Las tareas inmediatas, también las que lo son por la suya, y los sucesos que tienen
        #: que ir antes para que les toque (los inicios de lo anterior en ``[ ]``).
        self.immediate: dict[int, set[int]] = {}
        #: Si el orden de los métodos entre los demás sucesos puede importar.
        self.free = bool(checker.changes) and bool(points)
        self.variables: list[Any] = ["origen", *range(len(events)), *(("fin", i) for i in points)]
        bounds = self.bounds
        for i, event in enumerate(events):
            bounds.append(("origen", i, event.time or 0.0))
            if event.time is not None:
                bounds.append((i, "origen", -event.time))
        for ident in points:
            bounds += [(e, ("fin", ident), 0.0) for e in inside[ident]]
        networks = {parent: (network, order, b) for network, b, order, _, parent in choice}

        def end(ident: int) -> Any:
            return ("fin", ident) if ident in points else max(inside[ident])

        def walk(
            network: Any,
            order: list[int],
            binding: Binding,
            last: Any,
            now: bool,
            earlier: set[int],
        ) -> Any:
            """Lo último que acaba en la red, o ``last``, lo último de antes, si no hace nada."""
            if isinstance(network, Inline):
                return last
            if isinstance(network, TaskCall):
                (ident,) = order
                begin = points.get(ident, min(inside[ident]))
                if network.immediate or now:
                    self.immediate[ident] = earlier
                    self.free = True
                    for item in last:
                        bounds.extend([(item, begin, 0.0), (begin, item, 0.0)])
                stretched = False
                for item in network.constraints:
                    value = checker.value(item.value, binding, checker.init)
                    a, b = {
                        "start": ("origen", begin),
                        "end": ("origen", end(ident)),
                        "duration": (begin, end(ident)),
                    }[item.variable]
                    if item.comparator in ("=", ">="):
                        bounds.append((a, b, value))
                        stretched |= item.variable != "start"
                    if item.comparator in ("=", "<="):
                        bounds.append((b, a, -value))
                    self.free = True
                if ident not in points:
                    return [end(ident)]
                inner, children, own = networks[ident]
                found = walk(inner, list(children), own, last, network.immediate or now, earlier)
                bounds.extend((end(c), end(ident), 0.0) for c in children if c in points)
                return [end(ident)] if stretched else found
            groups = []
            for child in network.children:
                size = sum(1 for _ in _calls(child))
                groups.append((child, order[:size]))
                order = order[size:]
            if not isinstance(network, Sequence):
                each = []
                for child, group in groups:
                    each.append(walk(child, group, binding, last, now, earlier))
                    if isinstance(network, Parallel):
                        started = {e for i in group for e in inside[i] if events[e].opens >= 0}
                        earlier = earlier | started
                return [item for items in each if items is not last for item in items] or last
            done: list[int] = []
            for i, (child, group) in enumerate(groups):
                for first in done:
                    if first in points:
                        bounds.extend(
                            (end(first), e, 0.0) for other in group for e in inside[other]
                        )
                last = walk(child, group, binding, last, now and i == 0, earlier)
                done += group
            return last

        network, order, binding = networks[-1]
        walk(network, list(order), binding, ["origen"], False, set())

    def possible(self, path: tuple[int, ...]) -> bool:
        """``True`` si hay unos instantes que lo cumplan todo, con los sucesos en ese orden."""
        bounds = [*self.bounds, *((a, b, 0.0) for a, b in pairwise(path))]
        times = dict.fromkeys(self.variables, 0.0)
        for _ in range(len(times) + 1):
            changed = False
            for a, b, weight in bounds:
                if times[a] + weight > times[b] + TOLERANCE:
                    times[b] = times[a] + weight
                    changed = True
            if not changed:
                return True
        return False


def _satisfies(comparator: str, length: float, value: float) -> bool:
    difference = length - value
    return {
        "=": abs(difference) <= TOLERANCE,
        "<=": difference <= TOLERANCE,
        ">=": difference >= -TOLERANCE,
    }[comparator]


def _below(nodes: Mapping[int, Node], inside: Mapping[int, set[int]], ident: int) -> set[int]:
    return {event for child in nodes[ident].subtasks for event in inside[child]}


def _args(terms: Any, binding: Binding) -> tuple[str, ...]:
    return tuple(t.name if isinstance(t, Constant) else binding[t.name] for t in terms)


def _bound(parameters: Any, args: tuple[str, ...]) -> Binding:
    return {p.name: a for p, a in zip(parameters, args, strict=True)}


def _flat(node: Any) -> Iterator[Any]:
    if isinstance(node, (And, DurativeAnd)):
        for arg in node.args:
            yield from _flat(arg)
    else:
        yield node


def _calls(network: Any) -> Iterator[TaskCall]:
    if isinstance(network, TaskCall):
        yield network
    elif isinstance(network, Inline):
        assert network.condition == network.effect == And(), "inline sin comprobar"
    else:
        for child in network.children:
            yield from _calls(child)


def _matches(network: Any, order: tuple[int, ...], binding: Binding, shown: Any) -> bool:
    calls = list(_calls(network))
    return len(calls) == len(order) and all(
        shown[ident] == (call.name, _args(call.args, binding))
        for call, ident in zip(calls, order, strict=True)
    )


def _precedences(network: Any, order: list[int]) -> Iterator[tuple[int, int]]:
    """Los pares de tareas que ``( )`` ordena (``order``: las de la red, en su orden)."""
    if isinstance(network, (TaskCall, Inline)):
        return
    groups = []
    for child in network.children:
        size = sum(1 for _ in _calls(child))
        groups.append(order[:size])
        yield from _precedences(child, order[:size])
        order = order[size:]
    if isinstance(network, Sequence):
        for i, group in enumerate(groups):
            for later in groups[i + 1 :]:
                yield from product(group, later)


# --- El oráculo: todos los planes pequeños -------------------------------------------------------


def best_makespan(domain: Domain, problem: Problem, horizon: int) -> float | None:
    """La menor duración de un plan con los instantes enteros hasta ``horizon``, o ``None`` si
    no hay ninguno. Prueba todas las descomposiciones y todos los instantes: solo para
    problemas muy pequeños, sin recursión, con duraciones fijas y sin ``[ ]`` (que no prueba
    todos los órdenes)."""
    checker = Checker(domain, problem)
    best: float | None = None
    for calls, nodes, root in _decompositions(checker):
        lengths: list[float | None] = []
        for _, name, args in calls:
            durative = checker.durative.get(name)
            if durative is None:
                lengths.append(None)
                continue
            (constraint,) = durative.duration
            binding = _bound(durative.parameters, args)
            lengths.append(checker.value(constraint.value, binding, checker.init))
        for times in product(range(horizon + 1), repeat=len(calls)):
            end = max((t + (d or 0) for t, d in zip(times, lengths, strict=True)), default=0)
            if best is not None and end >= best:
                continue
            steps = [
                Step(ident, name, args, float(t), d)
                for (ident, name, args), t, d in zip(calls, times, lengths, strict=True)
            ]
            if checker.check(steps, nodes, root):
                best = end
    return best


def _decompositions(checker: Checker) -> Iterator[tuple[Any, list[Node], tuple[int, ...]]]:
    def expand(pending: Any, calls: Any, nodes: Any, fresh: int) -> Iterator[Any]:
        if not pending:
            yield calls, nodes
            return
        (ident, name, args), *rest = pending
        if name not in checker.tasks:
            yield from expand(rest, [*calls, (ident, name, args)], nodes, fresh)
            return
        task = checker.tasks[name]
        for method in task.methods:
            for binding in checker.bindings(method.variables, _bound(task.parameters, args)):
                found = [(c.name, _args(c.args, binding)) for c in _calls(method.network)]
                children = [(fresh + i, n, a) for i, (n, a) in enumerate(found)]
                node = Node(ident, name, args, method.name, tuple(c[0] for c in children))
                yield from expand([*children, *rest], calls, [*nodes, node], fresh + len(children))

    network = checker.problem.tasks_goal
    for binding in checker.bindings(checker.problem.goal_variables, {}):
        first = [(c.name, _args(c.args, binding)) for c in _calls(network)]
        root = tuple(range(1, len(first) + 1))
        pending = [(i, n, a) for i, (n, a) in zip(root, first, strict=True)]
        for calls, nodes in expand(pending, [], [], len(root) + 1):
            yield calls, nodes, root


__all__ = ["Checker", "Node", "Step", "best_makespan"]
