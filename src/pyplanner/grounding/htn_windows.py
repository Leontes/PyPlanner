"""Los hechos de una tarea HPDL que cambian con el tiempo, y cómo se trata cada uno.

Cambian con el tiempo los hechos de las ventanas (``(between a and b [and every n] p)``) y los de
los literales temporizados (``(at t p)``). Cada predicado se trata de una de estas formas:

* **Por sus intervalos,** si ninguna acción lo cambia, solo se consulta donde hay que cumplirlo
  (precondiciones, condiciones de métodos e inlines, ``over all``) y desplegarlo todo daría más de
  :data:`UNFOLD_LIMIT` literales temporizados. No está en el estado: cada paso que lo consulta tiene
  que caer en uno de sus intervalos, y eso lo resuelve la línea temporal
  (:mod:`pyplanner.grounding.windows`). Para el grounder, sus hechos son ciertos desde el principio.
  Es exacto y no necesita horizonte, pero la heurística no ve las ventanas: con pocas, desplegarlas
  da planes mejores (abrir una ventana es un paso del plan relajado).
* **Como literales temporizados,** los de PDDL 2.2 (ver :mod:`pyplanner.grounding.temporal`), si su
  valor decide algo: la condición de un efecto, un corte, un derivado, el objetivo, qué método
  se elige en una tarea con corte, o un proceso o un evento, que suceden solos y tienen que
  verlo en el estado. También si hay efectos continuos o duraciones variables, que van por
  programación lineal. Las ventanas periódicas se despliegan hasta el horizonte o, si no lo hay,
  hasta :data:`DEFAULT_HORIZON` unidades después del último instante escrito.
* **Con dos hechos,** si además lo cambia una acción (o un evento). Como en SIADEX, ``p`` es
  cierto porque lo ha hecho cierto el estado inicial o una acción, o porque está abierta su
  ventana (otro hecho, ``p@window``): que se cierre la ventana no borra lo primero. Borrar ``p``
  borra los dos, hasta que se abra la siguiente ventana. Si ninguna acción lo borra, la ventana
  va por sus intervalos.

Los que no consulta nadie no se miran.

**Los literales de un mismo instante** van por turnos, para que valgan los dos extremos de cada
ventana. El orden solo importa según cómo se consulta cada hecho: si solo cierto, conviene que se
abra el primero y se cierre el último; si solo falso, al revés. Así hay un momento en que todos
valen lo que se les pide, y ningún plan necesita otro orden. En medio van los que se consultan de
las dos formas: con uno por instante tampoco se pierde nada. Con dos o más haría falta probar cada
orden (2ⁿ estados): se abren todos y después se cierran todos, y una búsqueda agotada no demuestra
que no haya plan (``TimedFacts.doubt``). Tampoco lo demuestra si una ventana sin fin se ha cortado.
"""

import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn_control import has_control
from pyplanner.grounding.windows import Interval, Repeated, Windows, repeated
from pyplanner.loader.ast import (
    ALL,
    And,
    Atom,
    Domain,
    DurativeAnd,
    DurativeForall,
    DurativeWhen,
    Effect,
    Exists,
    Forall,
    Formula,
    Imply,
    Inline,
    Maintain,
    Not,
    Or,
    Predicate,
    Problem,
    Release,
    TimedCondition,
    TimedLiteral,
    When,
)

#: Hasta cuándo se repiten las ventanas que hay que desplegar, si no hay horizonte: unidades de
#: tiempo después del último instante escrito (las que usa SIADEX por defecto).
DEFAULT_HORIZON = 1000.0
#: Cuántos literales temporizados se admiten.
MAX_TIMED_LITERALS = 20_000
#: Hasta cuántos literales temporizados se despliegan todas las ventanas (ver el módulo).
UNFOLD_LIMIT = 1_000
#: El sufijo del hecho que dice que una ventana está abierta.
OPEN = "@window"


@dataclass(frozen=True)
class TimedFacts:
    """El dominio y el problema sin ventanas, y los hechos que van por sus intervalos.

    Attributes:
        windows: los intervalos de cada hecho que va por ellos (ver el módulo).
        by_windows: sus predicados.
        by_time: los predicados que cambian con literales temporizados.
        notes: lo que hay que avisar.
        doubt: por qué una búsqueda agotada no demuestra que no haya plan, si es así.
    """

    domain: Domain
    problem: Problem
    windows: dict[Atom, Windows] = field(default_factory=dict)
    by_windows: frozenset[str] = frozenset()
    by_time: frozenset[str] = frozenset()
    notes: tuple[str, ...] = ()
    doubt: str | None = None


def timed_facts(domain: Domain, problem: Problem, linear: bool) -> TimedFacts:
    """Reparte los hechos que cambian con el tiempo (ver el módulo). ``linear``: si la tarea
    necesita el programa lineal."""
    if not problem.windows and not problem.timed_literals:
        return TimedFacts(domain, problem)
    literals: dict[Atom, list[TimedLiteral]] = {}
    for literal in problem.timed_literals:
        literals.setdefault(literal.atom, []).append(literal)
    parts: dict[Atom, list[Repeated]] = {}
    for window in problem.windows:
        horizon = math.inf if problem.calendar.horizon is None else problem.calendar.horizon
        item = (
            Repeated(window.start, window.end)
            if window.every is None
            else repeated(window.start, window.end, window.every, horizon)
        )
        parts.setdefault(window.atom, []).append(item)
    consulted = _consulted(domain, problem)
    literals = {atom: found for atom, found in literals.items() if atom.predicate in consulted}
    parts = {atom: found for atom, found in parts.items() if atom.predicate in consulted}
    timed = {atom.predicate for atom in (*literals, *parts)}
    added, deleted = _changed(domain, problem)
    changed = (added | deleted) & timed
    decisive = set(timed) if linear else (_decisive(domain, problem) & timed)
    by_windows = timed - changed - decisive
    # Las ventanas de los que las acciones solo añaden, también, si no hay que cumplirlas mientras
    # dura una acción (podría empezar cumpliéndose por una cosa y seguir por la otra).
    opened_by_windows = changed - deleted - decisive - _lasting(domain)

    last = max(
        [0.0]
        + [item.end for items in parts.values() for item in items if item.end < math.inf]
        + [literal.time for literal in problem.timed_literals]
    )
    limit = problem.calendar.horizon
    limit = last + DEFAULT_HORIZON if limit is None else max(last, limit)

    if not linear and _unfolded(parts, literals, limit) <= UNFOLD_LIMIT:
        decisive = set(timed)  # pocas: se despliegan todas
        by_windows = timed - changed - decisive
        opened_by_windows = set()

    windows: dict[Atom, Windows] = {}
    init = set(problem.init)
    order = list(problem.init_order)
    timed_literals: list[TimedLiteral] = []
    cut_short = False

    def unfold(atom: Atom, items: Iterable[Repeated]) -> None:
        nonlocal cut_short
        items = tuple(items)
        cut_short = cut_short or any(i.last == math.inf for i in items)
        for start, end in Windows(items).intervals(limit):
            if start > 0:
                timed_literals.append(TimedLiteral(start, atom))
            elif atom not in init:
                init.add(atom)
                order.append(atom)
            if end < math.inf:
                timed_literals.append(TimedLiteral(end, atom, positive=False))
            if len(timed_literals) > MAX_TIMED_LITERALS:
                raise UnsupportedFeatureError(
                    f"las ventanas de {atom} se repiten demasiadas veces hasta {limit:g}: hace "
                    "falta un :time-horizon-limit menor"
                )

    for atom in sorted({*literals, *parts}, key=str):
        own = parts.get(atom, [])
        if atom.predicate in changed:
            timed_literals += literals.get(atom, [])
            if own and atom.predicate in opened_by_windows:
                opened_atom = Atom(atom.predicate + OPEN, atom.args)
                windows[opened_atom] = Windows(tuple(sorted(own)))
                init.add(opened_atom)
            elif own:
                unfold(Atom(atom.predicate + OPEN, atom.args), own)
            continue
        own = [*own, *(Repeated(*i) for i in _intervals(atom in init, literals.get(atom, [])))]
        if atom.predicate in by_windows:
            windows[atom] = Windows(tuple(sorted(own)))
            init.add(atom)
        else:
            init.discard(atom)
            unfold(atom, own)
    for atom in problem.init:  # los que son ciertos siempre, por si se exige que no lo sean
        if atom.predicate in by_windows and atom not in windows:
            windows[atom] = Windows((Repeated(0.0, math.inf),))

    timed_literals, doubt = _in_turns(timed_literals, *_signs(domain, problem))
    if cut_short:
        doubt = f"las ventanas periódicas solo se han repetido hasta {limit:g}"
    opened = {atom.predicate for atom in parts} & changed
    if opened:
        domain = cast(Domain, _opened(domain, opened, False))
        extra = tuple(
            Predicate(p.name + OPEN, p.parameters) for p in domain.predicates if p.name in opened
        )
        domain = replace(domain, predicates=(*domain.predicates, *extra))
        problem = replace(
            problem,
            goal=cast(Formula, _opened(problem.goal, opened, False)),
            tasks_goal=cast(Any, _opened(problem.tasks_goal, opened, False)),
        )
    problem = replace(
        problem,
        init=frozenset(init),
        init_order=tuple(order),
        timed_literals=tuple(timed_literals),
        windows=(),
    )
    notes = (
        (f"las ventanas periódicas se repiten hasta {limit:g} (:time-horizon-limit lo cambia)",)
        if cut_short
        else ()
    )
    by_time = {literal.atom.predicate for literal in timed_literals}
    by_windows |= {name + OPEN for name in opened & opened_by_windows}
    return TimedFacts(
        domain, problem, windows, frozenset(by_windows), frozenset(by_time), notes, doubt
    )


def _in_turns(
    literals: list[TimedLiteral], positive: set[str], negative: set[str]
) -> tuple[list[TimedLiteral], str | None]:
    """Los literales en orden, con el turno de cada uno en su instante (ver el módulo), y el
    ``doubt`` de :class:`TimedFacts`. ``positive`` y ``negative``: los predicados que se consultan
    ciertos y los que se consultan falsos."""
    found = []
    #: Los hechos que se consultan de las dos formas y cambian en cada instante.
    both: dict[float, set[str]] = {}

    def fact(literal: TimedLiteral) -> str:
        return str(literal.atom).replace(OPEN, "")

    changes = Counter((literal.time, fact(literal)) for literal in literals)
    for literal in sorted(literals, key=lambda item: (item.time, str(item.atom))):
        name = literal.atom.predicate.removesuffix(OPEN)
        if name in positive and name in negative:
            turn = 1 if literal.positive else 2
            both.setdefault(literal.time, set()).add(fact(literal))
        elif name in negative and changes[literal.time, fact(literal)] > 1:
            # Una ventana de un instante, o dos que se tocan: entre medias, es cierto.
            turn = 1 if literal.positive else 2
        else:
            turn = 0 if literal.positive == (name in positive) else 3
        found.append(replace(literal, turn=turn))
    for time, atoms in both.items():
        if len(atoms) > 1:
            return found, (
                f"en el instante {time:g} cambian a la vez {' y '.join(sorted(atoms)[:2])}, que se "
                "consultan ciertos y falsos, y solo se ha probado un orden"
            )
    return found, None


def _unfolded(
    parts: dict[Atom, list[Repeated]], literals: dict[Atom, list[TimedLiteral]], limit: float
) -> int:
    """Cuántos literales temporizados saldrían al desplegarlo todo hasta ``limit`` (contados hasta
    pasar de :data:`UNFOLD_LIMIT`)."""
    count = sum(len(found) for found in literals.values())
    for items in parts.values():
        for _ in Windows(tuple(items)).intervals(limit):
            count += 2
            if count > UNFOLD_LIMIT:
                return count
    return count


def _intervals(initial: bool, literals: list[TimedLiteral]) -> Iterator[Interval]:
    """Cuándo es cierto un hecho que solo cambian sus literales temporizados."""
    since = 0.0 if initial else None
    for literal in sorted(literals, key=lambda item: item.time):
        if literal.positive and since is None:
            since = literal.time
        elif not literal.positive and since is not None:
            yield since, literal.time
            since = None
    if since is not None:
        yield since, math.inf


# --- Qué cambia las acciones y qué decide algo --------------------------------------------------


def _nodes(node: object) -> Iterator[object]:
    if isinstance(node, (tuple, list)):
        for item in node:
            yield from _nodes(item)
    elif is_dataclass(node) and not isinstance(node, type):
        yield node
        for item in fields(node):
            yield from _nodes(getattr(node, item.name))


def _predicates(node: object) -> set[str]:
    return {item.predicate for item in _nodes(node) if isinstance(item, Atom)}


def _effects(domain: Domain, problem: Problem) -> Iterator[Effect]:
    """Los efectos que cambian hechos: los de las acciones, las inlines y los eventos (los
    procesos solo cambian números)."""
    yield from (action.effect for action in domain.actions)
    yield from (cast(Effect, action.effect) for action in domain.durative_actions)
    yield from (event.effect for event in domain.events)
    for inline in _nodes((domain.tasks, problem.tasks_goal)):
        if isinstance(inline, Inline):
            yield inline.effect


def _consulted(domain: Domain, problem: Problem) -> set[str]:
    """Los predicados que aparecen en alguna condición."""
    found = _decisive(domain, problem)
    found |= _predicates([action.precondition for action in domain.actions])
    found |= _predicates([action.condition for action in domain.durative_actions])
    found |= _predicates([m.precondition for task in domain.tasks for m in task.methods])
    for node in _nodes((domain.tasks, problem.tasks_goal)):
        if isinstance(node, Inline):
            found |= _predicates(node.condition)
    return found


def _lasting(domain: Domain) -> set[str]:
    """Los predicados de las condiciones ``over all``."""
    return {
        predicate
        for node in _nodes(domain.durative_actions)
        if isinstance(node, TimedCondition) and node.time == ALL
        for predicate in _predicates(node.arg)
    }


def _changed(domain: Domain, problem: Problem) -> tuple[set[str], set[str]]:
    """Los predicados que añade y los que borra alguna acción o inline."""
    added: set[str] = set()
    deleted: set[str] = set()

    def visit(node: object) -> None:
        if isinstance(node, Atom):
            added.add(node.predicate)
        elif isinstance(node, Not) and isinstance(node.arg, Atom):
            deleted.add(node.arg.predicate)
        elif isinstance(node, (Maintain, Release)):
            added.add(node.atom.predicate)
        elif isinstance(node, (When, DurativeWhen)):
            visit(node.arg)
        elif isinstance(node, (tuple, list)):
            for item in node:
                visit(item)
        elif is_dataclass(node) and not isinstance(node, type):
            for item in fields(node):
                visit(getattr(node, item.name))

    for effect in _effects(domain, problem):
        visit(effect)
    return added, deleted


def _signs(domain: Domain, problem: Problem) -> tuple[set[str], set[str]]:
    """Los predicados que se consultan ciertos y los que se consultan falsos. Los de una condición
    que decide algo (un efecto, un corte, un derivado), de las dos formas."""
    both = _deciding(domain, problem)
    signs = (set(both), set(both))

    def visit(node: object, positive: bool) -> None:
        if isinstance(node, Atom):
            signs[not positive].add(node.predicate)
        elif isinstance(node, Not):
            visit(node.arg, not positive)
        elif isinstance(node, Imply):
            visit(node.left, not positive)
            visit(node.right, positive)
        elif isinstance(node, (And, Or, DurativeAnd)):
            for arg in node.args:
                visit(arg, positive)
        elif isinstance(node, (Exists, Forall, TimedCondition, DurativeForall)):
            visit(node.arg, positive)
        else:
            for sign in signs:
                sign |= _predicates(node)

    visit(problem.goal, True)
    for action in domain.actions:
        visit(action.precondition, True)
    for durative in domain.durative_actions:
        visit(durative.condition, True)
    for task in domain.tasks:
        for method in task.methods:
            visit(method.precondition, True)
    for node in _nodes((domain.tasks, problem.tasks_goal)):
        if isinstance(node, Inline):
            visit(node.condition, True)
    return signs


def _decisive(domain: Domain, problem: Problem) -> set[str]:
    """Los predicados cuyo valor decide algo más que si se puede dar un paso."""
    found = _deciding(domain, problem) | _predicates(problem.goal)
    for node in _nodes(domain.durative_actions):
        if isinstance(node, TimedCondition) and node.time == ALL:
            found |= _optional(node.arg)
    return found


def _deciding(domain: Domain, problem: Problem) -> set[str]:
    """Los predicados de los que depende qué hace un paso, o cuáles se pueden dar, tanto si son
    ciertos como si son falsos. También los de los procesos y los eventos: suceden solos, y su
    condición decide qué pasa, así que sus hechos tienen que estar en el estado."""
    found = _predicates([rule.condition for rule in domain.derived])
    found |= _predicates([process.precondition for process in domain.processes])
    found |= _predicates([event.precondition for event in domain.events])
    for effect in _effects(domain, problem):
        for node in _nodes(effect):
            if isinstance(node, (When, DurativeWhen)):
                found |= _predicates(node.condition)
    formulas: list[Formula] = [action.precondition for action in domain.actions]
    for task in domain.tasks:
        for method in task.methods:
            formulas.append(method.precondition)
            if task.cut:
                found |= _predicates(method.precondition)
    for node in _nodes((domain.tasks, problem.tasks_goal, domain.durative_actions)):
        if isinstance(node, Inline):
            formulas.append(node.condition)
            if node.cut:
                found |= _predicates(node.condition)
        elif isinstance(node, TimedCondition):
            formulas.append(node.arg)
    for formula in formulas:
        if has_control(formula):
            found |= _predicates(formula)
    return found


def _optional(formula: Formula) -> set[str]:
    """Los predicados de una fórmula que no son de un literal que haya que cumplir."""
    if isinstance(formula, And):
        return {p for arg in formula.args for p in _optional(cast(Formula, arg))}
    if isinstance(formula, Forall):
        return _optional(formula.arg)
    if isinstance(formula, Atom) or (isinstance(formula, Not) and isinstance(formula.arg, Atom)):
        return set()
    return _predicates(formula)


def _opened(node: object, predicates: set[str], effect: bool) -> object:
    """``node`` con cada átomo de ``predicates`` cierto también si está abierta su ventana y, en
    un efecto, cada borrado, también de la ventana."""
    if isinstance(node, Atom):
        if effect or node.predicate not in predicates:
            return node
        return Or((node, Atom(node.predicate + OPEN, node.args)))
    if isinstance(node, (Maintain, Release)):
        return node
    if effect and isinstance(node, Not) and isinstance(node.arg, Atom):
        if node.arg.predicate not in predicates:
            return node
        return And((node, Not(Atom(node.arg.predicate + OPEN, node.arg.args))))
    if isinstance(node, tuple):
        mapped = tuple(_opened(item, predicates, effect) for item in node)
        return node if all(a is b for a, b in zip(mapped, node, strict=True)) else mapped
    if is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for item in fields(node):
            if not item.init or item.name == "head":
                continue
            inside = item.name == "effect" or (
                effect and item.name not in ("condition", "precondition")
            )
            value = getattr(node, item.name)
            new = _opened(value, predicates, inside)
            if new is not value:
                changes[item.name] = new
        return replace(node, **changes) if changes else node
    return node


__all__ = ["DEFAULT_HORIZON", "OPEN", "UNFOLD_LIMIT", "TimedFacts", "timed_facts"]
