"""El control de la búsqueda de HPDL en las fórmulas: el corte ``(! φ)`` y ``:sortby``.

HPDL evalúa las precondiciones como Prolog: de izquierda a derecha, ligando cada variable libre
con los hechos del estado en un orden. El corte se queda con la **primera ligadura** de su
fórmula, dadas las variables ya ligadas (``once``): si después falla algo, no se prueba otra.
``:sortby`` ordena las ligaduras de su fórmula por sus claves.

**El orden de los hechos.** SIADEX guarda el estado en una tabla hash, y sus ligaduras salen en
el orden en que se recorre esa tabla, que depende de su tamaño. PyPlanner usa un orden
declarado: el de ``:init`` tal como está escrito y, después, el orden en que cada hecho se ha
hecho cierto por última vez (un hecho que se añade va al final, aunque ya fuera cierto; los que
añade una misma acción, en el orden escrito de su efecto). Los hechos estáticos van en el orden
de ``:init``, y los derivados, en uno fijo (el de su número). ``:sortby`` ordena de forma
estable, así que los empates quedan en ese orden; los números se comparan por su valor y los
objetos por su nombre.

Lógicamente, el corte y ``:sortby`` son su fórmula, y así se instancian
(:mod:`pyplanner.grounding.htn`). En la búsqueda, :class:`Control` evalúa sobre el estado las
fórmulas que los llevan:

* **métodos:** solo valen las instancias cuya ligadura sale de evaluar la precondición con los
  parámetros de la tarea ligados, y en ese orden;
* **inlines:** las variables que la condición liga por primera vez (las que no aparecen en la
  tarea, en la precondición del método ni antes en su red) tienen que salir de evaluarla con
  las demás ligadas. Una ``:!inline`` cuya condición no da ninguna ligadura no hace nada;
* **acciones:** con sus parámetros ligados, la evaluación tiene que dar alguna ligadura;
* **efectos condicionales:** la condición de un ``when`` puede ligar variables propias, y su
  efecto se aplica una vez por cada ligadura (:class:`ControlledWhen`), en el orden en que
  salen: con un corte, solo la primera, y con ``:sortby``, en el orden de sus claves. De
  varias asignaciones (``assign``, ``scale-up``, ``scale-down``) a una variable, vale la última;
  los ``increase`` y ``decrease`` se suman. Como en PDDL, la condición se evalúa en el estado
  anterior a la acción (SIADEX aplica los efectos uno detrás de otro, y un ``when`` ve lo que
  han hecho los de delante).

El orden solo decide algo dentro de un corte, así que el estado solo lleva el de los hechos de
los predicados que aparecen dentro de alguno (:attr:`~pyplanner.grounding.htn_task.HTNState.order`).
Fuera de un corte, el orden de las ligaduras solo ordena los sucesores.

**El código que lee el estado** (``siadex.get_lunifiers``, ver :mod:`pyplanner.hpdl.python`):
las fórmulas que usan una función o un derivado con ese código también se evalúan aquí, llamando
al código con el estado (y guardando lo que da por estado); al instanciar, eso cuenta como que se
puede cumplir. ``get_lunifiers`` da los hechos de cualquier predicado en su orden, así que, con
ese código, todos los predicados llevan su orden en el estado. Lo mismo pasa con una función con
código cuyo argumento es una variable numérica de ``bind`` con un valor que cambia: se llama con
el valor de cada estado.
"""

import math
from collections import ChainMap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, cast

from pyplanner.grounding.htn_python import declared_object
from pyplanner.grounding.numeric import Const, NumericAssignment, apply_operation, satisfied
from pyplanner.grounding.task import GroundAction, GroundTask, State, mask_of
from pyplanner.hpdl.python import Facts, PythonCode
from pyplanner.loader.ast import (
    And,
    Arithmetic,
    Atom,
    Bind,
    CodeCall,
    Comparison,
    Constant,
    Cut,
    Domain,
    Effect,
    Equals,
    Exists,
    Expression,
    FluentTerm,
    Forall,
    ForallEffect,
    Formula,
    Imply,
    Maintain,
    Not,
    Number,
    NumericEffect,
    Or,
    Preference,
    Print,
    Problem,
    SortBy,
    Term,
    TypeTest,
    Variable,
    VariableValue,
    When,
)
from pyplanner.names import number_name

#: La posición en el efecto de un hecho que no sale de ningún átomo escrito: detrás de todos.
_LAST = 1 << 30
#: Cuántos resultados del código que lee el estado se guardan, como mucho.
_READ_MEMORY = 100_000

#: El valor de una variable: un objeto (su nombre) o un número (de ``bind``).
Value = str | float
Binding = Mapping[str, Value]
FactKey = tuple[str, tuple[str, ...]]

#: Las comparaciones, con la tolerancia de las condiciones numéricas (ver
#: :data:`pyplanner.grounding.numeric.TOLERANCE`).
_COMPARE = {
    "<": lambda a, b: satisfied(">", b - a),
    "<=": lambda a, b: satisfied(">=", b - a),
    ">": lambda a, b: satisfied(">", a - b),
    ">=": lambda a, b: satisfied(">=", a - b),
    "=": lambda a, b: satisfied("=", a - b),
}


@dataclass(frozen=True)
class Controlled:
    """Una fórmula con control de la búsqueda (ver el módulo).

    Attributes:
        formula: la precondición del método o de la acción, o la condición de la inline, tal
            como está escrita.
        parameters: los parámetros de su esquema, en el orden de los argumentos de sus
            acciones instanciadas (los del método, en una inline).
        bound: los que están ligados antes de evaluarla: los de la tarea (en un método), todos
            menos los que liga por primera vez (en una inline) o todos (en una acción).
        cut_inline: si es la condición de una ``:!inline``.
        task: la tarea compuesta, en la precondición de un método (vacío en otro caso).
        captured: en una inline, las variables numéricas que liga la precondición de su
            método, con la función auxiliar que lleva su valor.
    """

    formula: Formula
    parameters: tuple[str, ...]
    bound: tuple[str, ...]
    cut_inline: bool = False
    task: str = ""
    captured: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ControlledWhen:
    """Un ``when`` con variables propias que se aplica en la búsqueda (ver el módulo).

    Attributes:
        condition: su condición tal como está escrita.
        effect: su efecto, ya traducido: literales y efectos numéricos (el efecto de un
            ``when`` no puede llevar otra cosa).
        parameters: los parámetros de su esquema, en el orden de los argumentos de sus
            acciones instanciadas.
        variables: sus variables propias.
        ranks: la posición en el efecto escrito de su esquema de cada átomo que añade (en el
            orden de :func:`added_atoms`).
        guard: la condición de la ``:!inline`` que lo lleva: si no se cumple, no se aplica.
    """

    condition: Formula
    effect: Effect
    parameters: tuple[str, ...]
    variables: tuple[str, ...]
    ranks: tuple[int, ...] = ()
    guard: Formula | None = None


#: Lo que hacen los ``when`` de una acción (ver :meth:`Control.when_effects`).
WhenEffects = tuple[list[tuple[int, int]], list[int], list[NumericAssignment]]


def has_control(formula: Formula, reading: frozenset[str] = frozenset()) -> bool:
    """``True`` si la fórmula lleva un corte o un ``:sortby``, o usa alguna de las funciones o
    los derivados con código ``reading``, que leen el estado."""
    for item in _walk(formula):
        if isinstance(item, (Cut, SortBy)):
            return True
        if not reading:
            continue
        if isinstance(item, Atom) and item.predicate in reading:
            return True
        expressions = (
            (item.left, item.right)
            if isinstance(item, Comparison)
            else (item.value,)
            if isinstance(item, Bind)
            else ()
        )
        if any(t.function in reading for e in expressions for t in _fluent_terms(e)):
            return True
    return False


def _fluent_terms(expression: object) -> Iterator[FluentTerm | CodeCall]:
    if isinstance(expression, FluentTerm):
        yield expression
    elif isinstance(expression, CodeCall):
        yield expression
        for item in expression.args:
            yield from _fluent_terms(item)
    elif isinstance(expression, Arithmetic):
        for arg in expression.args:
            yield from _fluent_terms(arg)


def cut_predicates(formula: Formula) -> set[str]:
    """Los predicados de los átomos que aparecen dentro de algún corte de la fórmula."""
    return {
        atom.predicate
        for item in _walk(formula)
        if isinstance(item, Cut)
        for atom in _walk(item.arg)
        if isinstance(atom, Atom)
    }


def added_atoms(effect: Effect) -> tuple[Atom, ...]:
    """Los átomos que añade un efecto, en el orden en que están escritos."""
    if isinstance(effect, Atom):
        return (effect,)
    if isinstance(effect, Maintain):
        return (effect.atom,)
    if isinstance(effect, And):
        return tuple(a for arg in effect.args for a in added_atoms(cast(Effect, arg)))
    if isinstance(effect, (ForallEffect, When)):
        return added_atoms(effect.arg)
    return ()


def _walk(formula: Formula) -> Iterator[Formula]:
    yield formula
    if isinstance(formula, (And, Or)):
        for arg in formula.args:
            yield from _walk(cast(Formula, arg))
    elif isinstance(formula, Imply):
        yield from _walk(formula.left)
        yield from _walk(formula.right)
    elif isinstance(formula, (Not, Exists, Forall, Cut, SortBy, Preference)):
        yield from _walk(cast(Formula, formula.arg))


class Control:
    """Evalúa las fórmulas con control de la búsqueda de una tarea jerárquica (ver el módulo).

    Args:
        formulas: las fórmulas con control, por el nombre del esquema de sus acciones
            instanciadas (``tarea@método`` en los métodos).
        effects: los parámetros y los átomos que añade, en el orden escrito, cada esquema que
            añade hechos de los predicados con orden.
        ordered: los predicados cuyos hechos llevan su orden en el estado: los que aparecen
            dentro de algún corte (o todos, si hay código que lee el estado), salvo los
            estáticos y los derivados.
        task: la tarea instanciada; ``domain`` y ``problem``, de los que sale.
        whens: los ``when`` que se aplican en la búsqueda, por el nombre del esquema de sus
            acciones instanciadas.
    """

    def __init__(
        self,
        formulas: Mapping[str, Controlled],
        effects: Mapping[str, tuple[tuple[str, ...], tuple[Atom, ...]]],
        ordered: Iterable[str],
        task: GroundTask,
        domain: Domain,
        problem: Problem,
        whens: Mapping[str, tuple[ControlledWhen, ...]] | None = None,
    ) -> None:
        self.formulas = dict(formulas)
        self.whens = dict(whens or {})
        #: Las tareas con algún método con control, y las acciones e inlines con control.
        self.method_tasks = frozenset(c.task for c in self.formulas.values() if c.task)
        self.checked = frozenset(name for name, c in self.formulas.items() if not c.task)
        self.effects = dict(effects)
        self.fact_of: list[FactKey] = [
            (atom.predicate, tuple(cast(Constant, arg).name for arg in atom.args))
            for atom in task.facts
        ]
        self.fact_index = {key: i for i, key in enumerate(self.fact_of)}
        derived = set(domain.derived_predicates)
        self.ordered = frozenset(ordered) - derived
        self.ordered_mask = mask_of(
            i for i, (predicate, _) in enumerate(self.fact_of) if predicate in self.ordered
        )
        self.fluent: dict[str, list[tuple[int, tuple[str, ...]]]] = {}
        for i, (predicate, args) in enumerate(self.fact_of):
            self.fluent.setdefault(predicate, []).append((i, args))
        # Los ordenados, en el orden de :init (los hechos que la tarea no tiene son estáticos).
        self.init_order: list[int] = []
        self.static: dict[str, list[tuple[str, ...]]] = {}
        for atom in problem.init_order or sorted(problem.init, key=str):
            key = (atom.predicate, tuple(cast(Constant, arg).name for arg in atom.args))
            index = self.fact_index.get(key)
            if index is None:
                self.static.setdefault(key[0], []).append(key[1])
            elif key[0] in self.ordered:
                self.init_order.append(index)
        self.static_set = {(p, args) for p, rows in self.static.items() for args in rows}
        self.variable_index = {
            (term.function, tuple(cast(Constant, arg).name for arg in term.args)): i
            for i, term in enumerate(task.variables)
        }
        written = {
            (term.function, tuple(cast(Constant, arg).name for arg in term.args)): value
            for term, value in problem.values
        }
        computed = problem.computed  # las funciones con código (HPDL)
        self.static_values: Mapping[tuple[str, tuple[str, ...]], float] = (
            written if computed is None else ChainMap(written, cast(Any, computed))
        )
        declared = [(o.name, o.types) for o in (*domain.constants, *problem.objects)]
        #: El código de la tarea, y las funciones y los derivados con código que leen el estado,
        #: que se evalúan aquí (ver :mod:`pyplanner.hpdl.python`).
        self.code = computed if isinstance(computed, PythonCode) else None
        self.reading = frozenset() if self.code is None else self.code.impure
        self._declared = frozenset(name for name, _ in declared)
        self._allowed: dict[str, list[frozenset[str]]] = {}
        if self.code is not None:
            for name, parameters in self.code.derived_types.items():
                self._allowed[name] = [
                    frozenset(o for o, own in declared if domain.is_subtype(own, of))
                    for of in parameters
                ]
        self._read: dict[tuple[Any, ...], Any] = {}
        self.objects: dict[tuple[str, ...], tuple[str, ...]] = {}
        evaluated = [c.formula for c in self.formulas.values()]
        for group in self.whens.values():
            evaluated += [when.condition for when in group]
            evaluated += [when.guard for when in group if when.guard is not None]
        for formula in evaluated:
            for item in _walk(formula):
                needed: list[tuple[str, ...]] = []
                if isinstance(item, TypeTest):
                    needed.append(item.types)
                elif isinstance(item, (Exists, Forall)):
                    needed.extend(p.types for p in item.parameters)
                for types in needed:
                    if types not in self.objects:
                        self.objects[types] = tuple(
                            name for name, own in declared if domain.is_subtype(own, types)
                        )
        self._object_sets = {types: frozenset(names) for types, names in self.objects.items()}
        #: Por (método, tarea, variables ligadas): las instancias según sus valores.
        self._tables: dict[
            tuple[str, tuple[str, tuple[str, ...]], tuple[str, ...]],
            dict[tuple[str, ...], list[int]],
        ] = {}
        self._ranks: dict[int, dict[int, int]] = {}

    # --- El orden del estado ----------------------------------------------------------------

    def initial_order(self, facts: int) -> tuple[int, ...]:
        """El orden de los hechos con orden ciertos en el estado inicial: el de ``:init``."""
        return tuple(i for i in self.init_order if facts >> i & 1)

    def next_order(
        self,
        order: tuple[int, ...],
        state: State,
        action: GroundAction,
        facts: int,
        extra: Sequence[tuple[int, int]] = (),
    ) -> tuple[int, ...]:
        """El orden tras aplicar ``action`` en ``state`` (con ``order``), que deja ciertos
        ``facts``: sin los borrados y con los añadidos al final, en el orden escrito del
        efecto. ``extra`` son los que añaden sus ``when`` aplicados en la búsqueda, con su
        posición en el efecto escrito, en el orden de sus ligaduras."""
        mask = self.ordered_mask
        added = [f for f in action.add_facts if mask >> f & 1]
        for effect in action.conditional:
            if effect.add & mask and effect.condition.holds(state):
                added.extend(f for f in effect.add_facts if mask >> f & 1)
        later = [(position, f) for position, f in extra if mask >> f & 1]
        if not added and not later and not state.facts & ~facts & mask:
            return order
        if len(added) + len(later) > 1:
            rank = self._rank(action)
            keyed = [((rank.get(f, _LAST), 0, f), f) for f in added]
            keyed += [((position, 1, i), f) for i, (position, f) in enumerate(later)]
            keyed.sort(key=_first)
            added = [f for _, f in keyed]
        else:
            added += [f for _, f in later]
        new = dict.fromkeys(added)
        return (*(f for f in order if f not in new and facts >> f & 1), *new)

    def _rank(self, action: GroundAction) -> dict[int, int]:
        """La posición en el efecto escrito de cada hecho con orden que puede añadir la
        acción: la del primer átomo del efecto que lo produce."""
        rank = self._ranks.get(action.index)
        if rank is None:
            parameters, atoms = self.effects.get(action.name, ((), ()))
            binding = dict(zip(parameters, action.args, strict=False))
            candidates = {*action.add_facts, *(f for e in action.conditional for f in e.add_facts)}
            rank = {}
            for fact in candidates:
                predicate, args = self.fact_of[fact]
                for position, atom in enumerate(atoms):
                    if atom.predicate == predicate and all(
                        value
                        == (
                            term.name
                            if isinstance(term, Constant)
                            else binding.get(term.name, value)
                        )
                        for term, value in zip(atom.args, args, strict=True)
                    ):
                        rank[fact] = position
                        break
            self._ranks[action.index] = rank
        return rank

    # --- Métodos, inlines y acciones ----------------------------------------------------------

    def method_order(
        self,
        name: str,
        key: tuple[str, tuple[str, ...]],
        indices: Sequence[int],
        bindings: Callable[[int], Binding],
        state: State,
    ) -> tuple[list[int], bool]:
        """Las instancias ``indices`` del método ``name`` de la tarea ``key`` que salen de
        evaluar su precondición en ``state``, en ese orden, y si la evaluación ha dado alguna
        ligadura (aunque no tenga instancia: con corte de métodos, el método se elige igual).

        ``bindings`` da la ligadura de cada instancia."""
        controlled = self.formulas[name]
        binding = dict(zip(controlled.bound, key[1], strict=True))
        found = False
        chosen: dict[int, None] = {}
        for solution in self.solve(controlled.formula, binding, state):
            found = True
            names = tuple(n for n in controlled.parameters if n in solution)
            table = self._table(name, key, names, indices, bindings)
            chosen.update(dict.fromkeys(table.get(tuple(str(solution[n]) for n in names), ())))
        return list(chosen), found

    def _table(
        self,
        name: str,
        key: tuple[str, tuple[str, ...]],
        names: tuple[str, ...],
        indices: Sequence[int],
        bindings: Callable[[int], Binding],
    ) -> dict[tuple[str, ...], list[int]]:
        table = self._tables.get((name, key, names))
        if table is None:
            table = {}
            for index in indices:
                binding = bindings(index)
                table.setdefault(tuple(str(binding[n]) for n in names), []).append(index)
            self._tables[(name, key, names)] = table
        return table

    def allows(self, action: GroundAction, state: State) -> bool:
        """``True`` si la acción de una inline o de una acción con control vale en ``state``
        (ver el módulo)."""
        controlled = self.formulas[action.name]
        own = dict(zip(controlled.parameters, action.args, strict=True))
        binding: dict[str, Value] = {name: own[name] for name in controlled.bound}
        for name, function in controlled.captured:
            value = state.values[self.variable_index[(function, ())]]
            if value is not None:
                binding[name] = value
        free = [name for name in controlled.parameters if name not in binding]
        found = False
        for solution in self.solve(controlled.formula, binding, state):
            found = True
            if all(solution.get(name, own[name]) == own[name] for name in free):
                return True
        if controlled.cut_inline and not found:
            # La :!inline no hace nada: vale la instancia que no cambia nada (el grounder ha
            # podido simplificar su efecto condicionado, si la condición es estática).
            return not (
                action.add_facts
                or action.del_facts
                or action.numeric
                or any(effect.condition.holds(state) for effect in action.conditional)
            )
        return False

    # --- Efectos condicionales -------------------------------------------------------------

    def when_effects(self, action: GroundAction, state: State) -> WhenEffects | None:
        """Lo que hacen en ``state`` los ``when`` de ``action`` que se aplican en la búsqueda
        (ver el módulo): los hechos que añaden, con su posición en el efecto escrito y en el
        orden de las ligaduras; los que borran, y los efectos numéricos. ``None`` si alguno no
        está definido (usa una variable sin valor o divide por cero)."""
        added: list[tuple[int, int]] = []
        deleted: list[int] = []
        numbers: dict[int, list[Any]] = {}  # variable → [asignada, valor, incremento]
        for when in self.whens[action.name]:
            binding = dict(zip(when.parameters, action.args, strict=True))
            guard = when.guard
            if guard is not None and next(self.solve(guard, binding, state), None) is None:
                continue
            seen: set[tuple[Value | None, ...]] = set()
            for solution in self.solve(when.condition, binding, state):
                key = tuple(solution.get(name) for name in when.variables)
                if None in key or key in seen:
                    continue
                seen.add(key)
                if not self._apply(when, solution, state, added, deleted, numbers):
                    return None
        numeric = [
            NumericAssignment(variable, "assign", Const(value))
            if assigned
            else NumericAssignment(variable, "increase", Const(delta))
            for variable, (assigned, value, delta) in numbers.items()
        ]
        return added, deleted, numeric

    def _apply(
        self,
        when: ControlledWhen,
        binding: Binding,
        state: State,
        added: list[tuple[int, int]],
        deleted: list[int],
        numbers: dict[int, list[Any]],
    ) -> bool:
        """Aplica el efecto de ``when`` con ``binding``; ``False`` si no está definido."""
        position = 0
        for item in _effects(when.effect):
            if isinstance(item, NumericEffect):
                variable = self._variable(item.fluent, binding)
                if variable is None:
                    continue
                amount = self._evaluate(item.value, binding, state)
                current = numbers.setdefault(variable, [False, state.values[variable], 0.0])
                if amount is None or not _combine(current, item.op, amount):
                    return False
                continue
            atom = cast(Atom, item.arg if isinstance(item, Not) else item)
            values = tuple(_term(term, binding) for term in atom.args)
            index = self.fact_index.get((atom.predicate, cast(tuple[str, ...], values)))
            if isinstance(item, Not):
                if index is not None:
                    deleted.append(index)
                continue
            if index is not None:
                added.append((when.ranks[position], index))
            position += 1
        return True

    def _variable(self, fluent: FluentTerm, binding: Binding) -> int | None:
        args = tuple(_term(term, binding) for term in fluent.args)
        return self.variable_index.get((fluent.function, cast(tuple[str, ...], args)))

    # --- Evaluación -----------------------------------------------------------------------------

    def solve(self, formula: Formula, binding: Binding, state: State) -> Iterator[Binding]:
        """Las ligaduras que extienden ``binding`` y cumplen ``formula`` en ``state``, en el
        orden de HPDL (ver el módulo). Las ligaduras que devuelve no se modifican."""
        if isinstance(formula, Atom):
            yield from self._atom(formula, binding, state)
        elif isinstance(formula, And):
            yield from self._conjunction(formula.args, 0, binding, state)
        elif isinstance(formula, Cut):
            for solution in self.solve(formula.arg, binding, state):
                yield solution
                return
        elif isinstance(formula, SortBy):
            solutions = list(self.solve(formula.arg, binding, state))
            for key in reversed(formula.keys):
                solutions.sort(key=_by(key.variable.name), reverse=key.descending)
            yield from solutions
        elif isinstance(formula, Not):
            if next(self.solve(formula.arg, binding, state), None) is None:
                yield binding
        elif isinstance(formula, Or):
            for arg in formula.args:
                yield from self.solve(arg, binding, state)
        elif isinstance(formula, Imply):
            if next(self.solve(formula.left, binding, state), None) is None:
                yield binding
            else:
                yield from self.solve(formula.right, binding, state)
        elif isinstance(formula, Exists):
            yield from self._exists(formula, binding, state)
        elif isinstance(formula, Forall):
            names = [p.name for p in formula.parameters]
            domains = [self.objects[p.types] for p in formula.parameters]
            for combination in product(*domains):
                inner = {**binding, **dict(zip(names, combination, strict=True))}
                if next(self.solve(formula.arg, inner, state), None) is None:
                    return
            yield binding
        elif isinstance(formula, Equals):
            yield from self._equals(formula.left, formula.right, binding)
        elif isinstance(formula, Bind):
            yield from self._bind(formula, binding, state)
        elif isinstance(formula, Comparison):
            left = self._evaluate(formula.left, binding, state)
            right = self._evaluate(formula.right, binding, state)
            if left is not None and right is not None and _COMPARE[formula.comparator](left, right):
                yield binding
        elif isinstance(formula, TypeTest):
            yield from self._type_test(formula, binding)
        elif isinstance(formula, Print):
            yield binding
        elif isinstance(formula, Preference):
            yield from self.solve(cast(Formula, formula.arg), binding, state)
        else:  # pragma: no cover - el loader no produce otras fórmulas
            raise TypeError(f"fórmula inesperada: {formula!r}")

    def _conjunction(
        self, args: Sequence[object], i: int, binding: Binding, state: State
    ) -> Iterator[Binding]:
        if i == len(args):
            yield binding
            return
        for solution in self.solve(cast(Formula, args[i]), binding, state):
            yield from self._conjunction(args, i + 1, solution, state)

    def _atom(self, atom: Atom, binding: Binding, state: State) -> Iterator[Binding]:
        if atom.predicate in self.reading:
            for row in self._read_derived(atom, binding, state):
                extended = _unify(atom.args, row, binding)
                if extended is not None:
                    yield extended
            return
        values: list[str] = []
        for term in atom.args:
            value = term.name if isinstance(term, Constant) else binding.get(term.name)
            if not isinstance(value, str):
                break
            values.append(value)
        else:
            if self._holds((atom.predicate, tuple(values)), state):
                yield binding
            return
        for args in self._facts(atom.predicate, state):
            extended = _unify(atom.args, args, binding)
            if extended is not None:
                yield extended

    # --- El código que lee el estado ------------------------------------------------------------

    def _read_derived(self, atom: Atom, binding: Binding, state: State) -> list[tuple[str, ...]]:
        """Las ligaduras que da en ``state`` el código del derivado de ``atom``, que lee el
        estado: los argumentos de cada una, en el orden en que salen."""
        assert self.code is not None
        name = atom.predicate
        args = tuple(
            value if isinstance(value := _term(term, binding), str) else None for term in atom.args
        )
        key = (name, args, state.facts, getattr(state, "order", ()))
        found = self._read.get(key)
        if found is None:
            types = self.code.derived_types[name]
            found = [
                tuple(
                    declared_object(value, self._declared, allowed, of, name)
                    for value, allowed, of in zip(row, self._allowed[name], types, strict=True)
                )
                for row in self.code.call_derived(name, args, self._facts_in(state))
            ]
            self._remember(key, found)
        return cast(list[tuple[str, ...]], found)

    def _read_function(self, key: FactKey, state: State) -> float:
        """El valor en ``state`` de una función con código que lee el estado."""
        assert self.code is not None
        memo = (*key, state.facts, getattr(state, "order", ()))
        value = self._read.get(memo)
        if value is None:
            value = self.code.call(key[0], key[1], self._facts_in(state))
            self._remember(memo, value)
        return cast(float, value)

    def _remember(self, key: tuple[Any, ...], value: Any) -> None:
        if len(self._read) >= _READ_MEMORY:
            self._read.clear()
        self._read[key] = value

    def _facts_in(self, state: State) -> Facts:
        """Los hechos ciertos de cada predicado en ``state``, para ``siadex.get_lunifiers``."""
        return lambda predicate: self._facts(predicate, state)

    def _holds(self, key: FactKey, state: State) -> bool:
        index = self.fact_index.get(key)
        if index is not None:
            return bool(state.facts >> index & 1)
        return key in self.static_set

    def _facts(self, predicate: str, state: State) -> list[tuple[str, ...]]:
        """Los argumentos de los hechos ciertos de ``predicate``, en su orden."""
        if predicate in self.ordered:
            fact_of = self.fact_of
            order: tuple[int, ...] = getattr(state, "order", ())
            return [fact_of[i][1] for i in order if fact_of[i][0] == predicate]
        fluent = self.fluent.get(predicate)
        if fluent is not None:
            facts = state.facts
            return [args for i, args in fluent if facts >> i & 1]
        return self.static.get(predicate, [])

    def _exists(self, formula: Exists, binding: Binding, state: State) -> Iterator[Binding]:
        names = {p.name for p in formula.parameters}
        inner = {k: v for k, v in binding.items() if k not in names}
        seen: list[dict[str, Value]] = []
        for solution in self.solve(formula.arg, inner, state):
            if not all(self._typed(solution.get(p.name), p.types) for p in formula.parameters):
                continue
            outer = dict(binding)
            outer.update((k, v) for k, v in solution.items() if k not in names)
            if outer not in seen:
                seen.append(outer)
                yield outer

    def _typed(self, value: Value | None, types: tuple[str, ...]) -> bool:
        return value is None or (isinstance(value, str) and value in self._object_sets[types])

    def _equals(self, left: Term, right: Term, binding: Binding) -> Iterator[Binding]:
        a, b = _term(left, binding), _term(right, binding)
        if a is not None and b is not None:
            if a == b:
                yield binding
        elif a is None and b is not None and isinstance(left, Variable):
            yield {**binding, left.name: b}
        elif b is None and a is not None and isinstance(right, Variable):
            yield {**binding, right.name: a}

    def _bind(self, formula: Bind, binding: Binding, state: State) -> Iterator[Binding]:
        if isinstance(formula.value, (Variable, Constant)):
            yield from self._equals(formula.variable, formula.value, binding)
            return
        value = self._evaluate(formula.value, binding, state)
        if value is None:
            return
        current = binding.get(formula.variable.name)
        if current is None:
            yield {**binding, formula.variable.name: value}
        elif current == value:
            yield binding

    def _type_test(self, formula: TypeTest, binding: Binding) -> Iterator[Binding]:
        term = formula.term
        value = _term(term, binding)
        if value is not None:
            if self._typed(value, formula.types):
                yield binding
        elif isinstance(term, Variable):
            for name in self.objects[formula.types]:
                yield {**binding, term.name: name}

    def _evaluate(self, expression: Expression, binding: Binding, state: State) -> float | None:
        if isinstance(expression, Number):
            return expression.value
        if isinstance(expression, VariableValue):
            value = binding.get(expression.variable.name)
            return None if value is None or isinstance(value, str) else value
        if isinstance(expression, FluentTerm):
            args: list[str] = []
            for term in expression.args:
                arg = _term(term, binding)
                if not isinstance(arg, str):
                    return None
                args.append(arg)
            key = (expression.function, tuple(args))
            if expression.function in self.reading:
                return self._read_function(key, state)
            index = self.variable_index.get(key)
            if index is not None:
                return state.values[index]
            return self.static_values.get(key)
        if isinstance(expression, CodeCall):
            return self._code_call(expression, binding, state)
        if isinstance(expression, Arithmetic):
            values: list[float] = []
            for operand in expression.args:
                number = self._evaluate(operand, binding, state)
                if number is None:
                    return None
                values.append(number)
            return apply_operation(expression.op, values)
        return None

    def _code_call(self, call: CodeCall, binding: Binding, state: State) -> float | None:
        """El valor en ``state`` de una función con código con argumentos que son expresiones
        (lo que liga ``bind`` a sus variables numéricas): ``None`` si alguno no está definido o
        es infinito."""
        names: list[str] = []
        for arg in call.args:
            if isinstance(arg, (Variable, Constant)):
                value = _term(arg, binding)
                if not isinstance(value, str):
                    return None
                names.append(value)
                continue
            number = self._evaluate(arg, binding, state)
            if number is None or not math.isfinite(number):
                return None
            names.append(number_name(number))
        key = (call.function, tuple(names))
        if call.function in self.reading:
            return self._read_function(key, state)
        return self.static_values.get(key)


def _effects(effect: Effect) -> Iterator[Atom | Not | NumericEffect]:
    """Los literales y los efectos numéricos de un efecto, en el orden escrito."""
    if isinstance(effect, And):
        for arg in effect.args:
            yield from _effects(cast(Effect, arg))
    elif isinstance(effect, (Atom, Not, NumericEffect)):
        yield effect


def _combine(current: list[Any], op: str, amount: float) -> bool:
    """Aplica un efecto numérico detrás de los anteriores de la misma variable (``current``:
    si alguno asigna, el valor y, si solo suman, lo que suman); ``False`` si no está
    definido."""
    if op in ("increase", "decrease"):
        sign = 1.0 if op == "increase" else -1.0
        if current[1] is None:
            return False
        current[1] += sign * amount
        current[2] += sign * amount
        return True
    if op == "assign":
        current[0], current[1] = True, amount
        return True
    if current[1] is None or (op == "scale-down" and amount == 0):
        return False
    current[0] = True
    current[1] = current[1] * amount if op == "scale-up" else current[1] / amount
    return True


def _first(item: tuple[tuple[int, int, int], int]) -> tuple[int, int, int]:
    return item[0]


def _term(term: Term, binding: Binding) -> Value | None:
    return term.name if isinstance(term, Constant) else binding.get(term.name)


def _unify(terms: tuple[Term, ...], values: tuple[str, ...], binding: Binding) -> Binding | None:
    extended: dict[str, Value] | None = None
    for term, value in zip(terms, values, strict=True):
        if isinstance(term, Constant):
            if term.name != value:
                return None
            continue
        current = (binding if extended is None else extended).get(term.name)
        if current is None:
            if extended is None:
                extended = dict(binding)
            extended[term.name] = value
        elif current != value:
            return None
    return binding if extended is None else extended


def _by(name: str) -> Callable[[Binding], tuple[int, float, str]]:
    """La clave de :sortby de la variable ``name`` en una ligadura."""
    return lambda binding: _sort_key(binding.get(name))


def _sort_key(value: Value | None) -> tuple[int, float, str]:
    """La clave de :sortby: los números por su valor y los objetos por su nombre."""
    if isinstance(value, str):
        return (1, 0.0, value)
    if value is None:
        return (2, 0.0, "")
    return (0, float(value), "")


__all__ = [
    "Control",
    "Controlled",
    "ControlledWhen",
    "WhenEffects",
    "added_atoms",
    "cut_predicates",
    "has_control",
]
