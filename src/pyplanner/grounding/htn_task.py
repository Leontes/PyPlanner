"""La tarea jerárquica: búsqueda por progresión sobre la red de tareas de HPDL.

Un estado es el estado clásico (hechos y valores) más la red de tareas pendiente
(:class:`HTNState`). Cada paso se da sobre una de las **tareas elegibles**: las primeras de cada
secuencia, en cualquier rama de un bloque sin orden. Según la tarea:

* **primitiva:** se aplica una de sus acciones aplicables, y la tarea sale de la red;
* **inline:** se aplica su pseudoacción (coste 0), y sale de la red;
* **compuesta:** se aplica uno de sus métodos aplicables (coste 0, sin cambiar los hechos), y
  la tarea se sustituye por la red del método.

Si alguna tarea elegible es inmediata (``!``), el paso tiene que ser sobre una de ellas: empieza
justo al acabar lo anterior, sin nada en medio. Una tarea compuesta inmediata pasa la
inmediatez a las primeras tareas de la red de su método.

El objetivo es la red vacía en un estado que cumple el objetivo de estado del problema.

**Heurísticas: la composición relajada** (Höller et al., 2018). :attr:`HTNTask.composition`
es una tarea clásica con las mismas acciones y, además de los hechos del estado, dos por cada
tarea (y por cada inline de una red): ``done``, que se ha realizado, y ``ok``, que no hace
falta realizarla. Cada primitiva y cada inline añade los dos de su tarea; cada método exige
los ``done`` de las tareas de su red y añade los de la suya. El objetivo es fijo: todos los
``ok`` y el objetivo de estado. Para evaluar un estado se ponen ciertos los ``ok`` de las
tareas que no están en su red (:meth:`Composition.relaxed`). Así h_add, h_FF o goal-count
estiman lo que cuesta realizar lo pendiente, y una tarea pendiente que no se puede realizar
ni en la relajación es un callejón sin salida. Los métodos y las inlines cuestan allí lo que un
paso (:data:`STEP_COST`), salvo para las heurísticas admisibles, que usan su coste real (0).

**Numeración de los pasos.** Una misma acción puede servir para dos tareas elegibles distintas
(en ``< (a b) (a c) >``, la acción de ``a``) y dar sucesores distintos. El paso es entonces la
acción y la tarea, que es la ``k``-ésima elegible en la que puede ir esa acción, en el orden de
la red. El paso se numera como ``acción + k·N``, con ``N`` el número de acciones: con ``k = 0``,
que es lo normal, el índice de la acción. :meth:`HTNTask.action_at` descodifica el número.
"""

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import groupby
from typing import Any, cast

from pyplanner.grounding.htn import (
    CAPTURED,
    EMPTY,
    SEPARATOR,
    GroundInlineLeaf,
    GroundNetwork,
    GroundOverlap,
    GroundRunningLeaf,
    GroundSequence,
    GroundTaskLeaf,
    HTNGrounding,
    MethodInstance,
    TaskKey,
    leaves,
    rebuilt,
)
from pyplanner.grounding.htn_control import Control
from pyplanner.grounding.htn_points import START_POINT
from pyplanner.grounding.numeric import NumericCondition, variables_of
from pyplanner.grounding.task import Condition, GroundAction, GroundTask, State, mask_of
from pyplanner.loader.ast import Atom, Constant

#: El coste de los métodos y las inlines en la composición relajada que guía la búsqueda: el
#: de un paso. En el plan no cuestan nada, pero cada uno es un paso de la búsqueda, y con coste
#: 0 el plan relajado no distingue las descomposiciones largas de las cortas.
STEP_COST = 1.0
#: El prefijo de las variables auxiliares de los bind que capturan los métodos.
CAPTURED_PREFIX = f"{CAPTURED}{SEPARATOR}"
#: Las heurísticas admisibles, que usan la composición con el coste real (0) de los métodos.
ADMISSIBLE = frozenset({"blind", "hmax"})

#: Una tarea elegible: dónde está en la red (los índices de sus antecesores) y la hoja.
Eligible = tuple[tuple[int, ...], GroundTaskLeaf | GroundInlineLeaf]


class HTNState(State):
    """Un estado de la búsqueda jerárquica: los hechos, los valores y la red pendiente.

    A diferencia de :class:`State`, se compara también por la red: dos estados con los mismos
    hechos y distinta red pendiente son distintos. Con corte en las fórmulas, también por
    ``order``: el orden en que se han hecho ciertos los hechos de los predicados que aparecen
    dentro de un corte (ver :mod:`pyplanner.grounding.htn_control`).
    """

    network: GroundNetwork
    order: tuple[int, ...]
    _hash: int

    def __new__(
        cls,
        facts: int,
        values: tuple[float | None, ...] = (),
        network: GroundNetwork = EMPTY,
        order: tuple[int, ...] = (),
    ) -> "HTNState":
        self = super().__new__(cls, facts, values)
        self.network = network
        self.order = order
        self._hash = hash((facts, values, network, order))
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HTNState):
            return False
        return (
            self._hash == other._hash
            and tuple.__eq__(self, other)
            and self.network == other.network
            and self.order == other.order
        )

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return self._hash

    def __reduce__(self) -> tuple[type["HTNState"], tuple[Any, ...]]:
        # Con la red: el portfolio pasa la tarea a los procesos de spawn con pickle.
        return (HTNState, (self.facts, self.values, self.network, self.order))

    def __repr__(self) -> str:
        order = f", order={self.order}" if self.order else ""
        return f"HTNState(facts={self.facts}, values={self.values}, network={self.network}{order})"


@dataclass(frozen=True)
class HTNTask(GroundTask):
    """Una tarea HPDL instanciada para la búsqueda por progresión (ver el módulo).

    Attributes:
        primitive: las acciones de cada tarea primitiva.
        methods: los métodos de cada tarea compuesta (índices de sus pseudoacciones), en el
            orden en que están escritos.
        instances: cada método, por el índice de su pseudoacción.
        inlines: los índices de las pseudoacciones de las inlines.
        writing: los de las inlines con un efecto escrito (ver :meth:`writes`).
        spelling: la grafía declarada de los nombres que no están en minúsculas.
        cut: las tareas con corte de métodos: de ellas solo se usa el primer método, en el
            orden de ``methods``, con alguna instancia aplicable (y todas sus ligaduras).
        control: el control de la búsqueda en las fórmulas (el corte y ``:sortby``), si lo
            hay (ver :mod:`pyplanner.grounding.htn_control`).
        when_effects: los efectos de los ``when`` que se aplican en la búsqueda, por el índice
            de su acción: no están en ella, pero la composición relajada los usa.
    """

    primitive: Mapping[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    methods: Mapping[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    instances: Mapping[int, MethodInstance] = field(default_factory=dict)
    inlines: frozenset[int] = frozenset()
    writing: frozenset[int] = frozenset()
    spelling: Mapping[str, str] = field(default_factory=dict)
    cut: frozenset[str] = frozenset()
    control: Control | None = None
    when_effects: Mapping[int, GroundAction] = field(default_factory=dict)

    @classmethod
    def from_grounding(cls, grounding: HTNGrounding, separation: float = 0.0) -> "HTNTask":
        """La tarea de búsqueda de un grounding jerárquico: empieza con la tarea raíz. Con
        acciones durativas, una :class:`~pyplanner.grounding.htn_temporal.TemporalHTNTask`, con
        ``separation`` entre los pasos que dependen uno de otro si el dominio no tiene efectos
        continuos (ver :func:`~pyplanner.grounding.htn_temporal.temporal_htn_task`)."""
        if grounding.world is not None:
            from pyplanner.grounding.htn_discrete import discrete_htn_task

            return discrete_htn_task(grounding)
        if grounding.temporal is not None:
            from pyplanner.grounding.htn_temporal import temporal_htn_task

            return temporal_htn_task(grounding, grounding.temporal, separation)
        task = grounding.task
        values: dict[str, Any] = {f.name: getattr(task, f.name) for f in fields(GroundTask)}
        control = grounding.control
        order = control.initial_order(task.init.facts) if control is not None else ()
        values["init"] = HTNState(
            task.init.facts, task.init.values, GroundTaskLeaf(grounding.root), order
        )
        return cls(
            **values,
            primitive=grounding.primitive,
            methods=grounding.methods,
            instances=grounding.instances,
            inlines=grounding.inlines,
            writing=grounding.writing,
            spelling=grounding.spelling,
            cut=grounding.cut,
            control=control,
            when_effects=grounding.when_effects,
        )

    # --- Pasos ------------------------------------------------------------------------------

    def writes(self, action: GroundAction) -> bool:
        """Si el paso cambia algo, para la separación que lo sigue: una acción (el inicio o el
        fin de una durativa), siempre; un método, nunca; una inline, si su efecto escrito no es
        vacío, aunque la instanciación le haya quitado lo que nadie lee."""
        index = action.index % len(self.actions)
        if index in self.instances:
            return False
        if index not in self.inlines:
            return True
        base = self.actions[index]
        return bool(
            index in self.writing
            or base.add_facts
            or base.del_facts
            or base.numeric
            or base.conditional
            or index in self.when_effects
        )

    def is_step(self, action: GroundAction) -> bool:
        """``True`` si el paso sale en el plan: una acción primitiva, no un método ni una
        inline."""
        index = action.index % len(self.actions)
        return index not in self.instances and index not in self.inlines

    def action_at(self, index: int) -> GroundAction:
        """El paso con ese número (ver el módulo): la acción, renumerada si ``k > 0``."""
        action = self.actions[index % len(self.actions)]
        return action if index == action.index else _renumbered(action, index)

    def shown(self, name: str) -> str:
        """El nombre con su grafía declarada."""
        return self.spelling.get(name, name)

    def options(self, leaf: GroundTaskLeaf | GroundInlineLeaf) -> tuple[int, ...]:
        """Las acciones que pueden ir en una tarea de la red: las de una primitiva, los
        métodos de una compuesta o la pseudoacción de una inline."""
        if isinstance(leaf, GroundInlineLeaf):
            return leaf.actions
        return self.primitive.get(leaf.key) or self.methods.get(leaf.key, ())

    def is_timed_literal(self, action: int) -> bool:
        """``True`` si el paso es un literal temporizado."""
        return False

    def leaf_ready(self, leaf: GroundTaskLeaf | GroundInlineLeaf, state: State) -> bool:
        """``True`` si las acciones de una tarea elegible se pueden aplicar ya: siempre (con
        procesos y eventos, sus restricciones de tiempo pueden obligar a esperar, ver
        :mod:`pyplanner.grounding.htn_discrete`)."""
        return True

    def outside_network(self, action: int) -> bool:
        """``True`` si el paso no es de ninguna tarea de la red: un literal temporizado o, con
        procesos y eventos, una espera."""
        return self.is_timed_literal(action)

    def placed(
        self, leaf: GroundTaskLeaf, sub: GroundNetwork, method: int, state: State | None = None
    ) -> GroundNetwork:
        """La red ``sub`` del método ``method`` tal como queda en el lugar de su tarea al
        aplicarlo en ``state``: si es inmediata, lo son sus primeras tareas."""
        return immediate_start(sub) if leaf.immediate else sub

    def remainder(
        self, leaf: GroundTaskLeaf | GroundInlineLeaf, action: int, state: State | None = None
    ) -> GroundNetwork:
        """Lo que queda en la red de una primitiva o una inline al aplicar su acción en ``state``:
        nada."""
        return EMPTY

    def realizing(self, key: TaskKey) -> tuple[int, ...]:
        """Las acciones que dejan realizada la tarea primitiva ``key``."""
        return self.primitive[key]

    @property
    def relaxable(self) -> tuple[GroundAction, ...]:
        """Las acciones sobre las que se construye la composición relajada."""
        return self.actions

    def applicable(self, state: State) -> Iterator[GroundAction]:
        """Los pasos posibles en ``state``, en el orden de la red y, en cada tarea, en el de
        sus acciones (los métodos, en el orden en que están escritos)."""
        assert isinstance(state, HTNState)
        actions = self.actions
        size = len(actions)
        seen: dict[int, int] = {}
        steps: list[GroundAction] = []
        control = self.control
        for _, leaf in eligible(state.network):
            if not self.leaf_ready(leaf, state):
                continue
            options = self.options(leaf)
            if (
                control is not None
                and isinstance(leaf, GroundTaskLeaf)
                and leaf.key[0] in control.method_tasks
            ):
                number = {}
                for index in options:
                    number[index] = k = seen.get(index, 0)
                    seen[index] = k + 1
                for index in self._controlled_methods(leaf.key, options, state):
                    k = number[index]
                    action = actions[index]
                    steps.append(action if k == 0 else _renumbered(action, index + k * size))
                continue
            # Con corte de métodos, solo el primer método con alguna instancia aplicable.
            chosen: str | None = None
            cut = isinstance(leaf, GroundTaskLeaf) and leaf.key[0] in self.cut
            # Una inline con valores capturados por su método se evalúa con ellos.
            view = _filled(state, leaf) if isinstance(leaf, GroundInlineLeaf) else state
            for index in options:
                k = seen.get(index, 0)
                seen[index] = k + 1
                action = actions[index]
                if cut:
                    method = self.instances[index].name
                    if chosen is not None and method != chosen:
                        continue
                if _ready(action, view, self.instances) and (
                    control is None
                    or action.name not in control.checked
                    or control.allows(action, view)
                ):
                    if cut:
                        chosen = self.instances[index].name
                    steps.append(action if k == 0 else _renumbered(action, index + k * size))
        return iter(steps)

    def _controlled_methods(
        self, key: TaskKey, options: tuple[int, ...], state: HTNState
    ) -> list[int]:
        """Los métodos aplicables de una tarea con algún método con control de la búsqueda:
        los de cada método con control, en el orden en que salen de evaluar su precondición
        (ver :mod:`pyplanner.grounding.htn_control`). Con corte de métodos, solo los del primer
        método cuya precondición se cumple."""
        control = self.control
        assert control is not None
        actions = self.actions
        found: list[int] = []
        for method, group in groupby(options, key=lambda i: self.instances[i].name):
            indices = list(group)
            name = f"{key[0]}{SEPARATOR}{method}"
            if name in control.formulas:
                ordered, holds = control.method_order(
                    name, key, indices, lambda i: dict(self.instances[i].binding), state
                )
                chosen = [i for i in ordered if _ready(actions[i], state, self.instances)]
            else:
                chosen = [i for i in indices if _ready(actions[i], state, self.instances)]
                holds = bool(chosen)
            found.extend(chosen)
            if holds and key[0] in self.cut:
                break
        return found

    def transition(self, state: State, action: GroundAction) -> tuple[State | None, float]:
        assert isinstance(state, HTNState)
        size = len(self.actions)
        base, k = self.actions[action.index % size], action.index // size
        path, leaf = self.locate(state.network, base.index, k)
        instance = self.instances.get(base.index)
        if instance is not None:  # un método: no cambia los hechos
            sub = instance.network
            if base.numeric:  # los bind que usan sus inlines: su valor, a la red
                captured = tuple(
                    (a.variable, cast(float, a.new_value(state.values))) for a in base.numeric
                )
                sub = _with_captured(sub, captured)
            assert isinstance(leaf, GroundTaskLeaf)
            network = replace_at(state.network, path, self.placed(leaf, sub, base.index, state))
            return HTNState(state.facts, state.values, network, state.order), 0.0
        view = _filled(state, leaf) if isinstance(leaf, GroundInlineLeaf) else state
        found = self._with_whens(base, view)
        if found is None:
            return None, base.cost
        applied, extra = found
        successor = GroundTask.apply(self, State(view.facts, view.values), applied)
        if successor is None:
            return None, base.cost
        network = replace_at(state.network, path, self.remainder(leaf, base.index, view))
        order = self._next_order(state, view, base, successor.facts, extra)
        return HTNState(
            successor.facts, _emptied(successor.values, leaf), network, order
        ), base.cost

    def _with_whens(
        self, base: GroundAction, view: State
    ) -> tuple[GroundAction, list[tuple[int, int]]] | None:
        """La acción con lo que hacen en ``view`` sus ``when`` que se aplican en la búsqueda,
        con sus ligaduras en el orden de HPDL, y los hechos que añaden (ver
        :meth:`~pyplanner.grounding.htn_control.Control.when_effects`). ``None`` si alguno no
        está definido."""
        control = self.control
        if control is None or base.name not in control.whens:
            return base, []
        found = control.when_effects(base, view)
        if found is None:
            return None
        extra, deleted, numeric = found
        if not extra and not deleted and not numeric:
            return base, extra
        applied = replace(
            base,
            add_facts=(*base.add_facts, *(f for _, f in extra)),
            del_facts=(*base.del_facts, *deleted),
            numeric=(*base.numeric, *numeric),
        )
        return applied, extra

    def _next_order(
        self,
        state: HTNState,
        view: State,
        base: GroundAction,
        facts: int,
        extra: list[tuple[int, int]],
    ) -> tuple[int, ...]:
        """El orden de los hechos del sucesor (ver :attr:`HTNState.order`)."""
        control = self.control
        if control is None or not control.ordered_mask:
            return state.order
        return control.next_order(state.order, view, base, facts, extra)

    def apply(self, state: State, action: GroundAction) -> State | None:
        return self.transition(state, action)[0]

    def is_goal(self, state: State) -> bool:
        """``True`` si no quedan tareas y se cumple el objetivo de estado."""
        network = state.network if isinstance(state, HTNState) else EMPTY
        return network == EMPTY and super().is_goal(state)

    @property
    def path_independent(self) -> bool:
        # El estado lleva la red pendiente: lo que viene después solo depende de él.
        return True

    def with_unit_costs(self) -> "HTNTask":
        """La tarea con las primitivas a coste 1; los métodos y las inlines siguen sin
        coste."""
        actions = tuple(
            replace(action, cost=1.0) if self.is_step(action) else action for action in self.actions
        )
        return replace(self, actions=actions)

    @cached_property
    def composition(self) -> "Composition":
        """La composición relajada (ver el módulo)."""
        return _composition(self)

    @property
    def relaxation(self) -> GroundTask:
        return self.composition.task

    def locate(self, network: GroundNetwork, index: int, k: int) -> Eligible:
        """La ``k``-ésima tarea elegible en la que puede ir la acción ``index``."""
        for path, leaf in eligible(network):
            if index in self.options(leaf):
                if k == 0:
                    return path, leaf
                k -= 1
        raise ValueError(f"el paso {index} no tiene dónde ir en la red {network}")


# --- La composición relajada -------------------------------------------------------------


@dataclass(frozen=True)
class Composition:
    """La composición relajada de una tarea jerárquica (ver el módulo).

    Attributes:
        task: la tarea clásica, con las mismas acciones que la jerárquica (los métodos y las
            inlines, con coste :data:`STEP_COST`).
        ok_task: el hecho ``ok`` de cada tarea.
        ok_inline: el de cada inline (por sus pseudoacciones).
        all_ok: todos los ``ok``.
        original: las acciones de la tarea jerárquica (para el coste real).
    """

    task: GroundTask
    ok_task: Mapping[TaskKey, int]
    ok_inline: Mapping[tuple[int, ...], int]
    all_ok: int
    original: tuple[GroundAction, ...] = ()

    def for_heuristic(self, name: str) -> GroundTask:
        """La tarea sobre la que se calcula la heurística ``name``: :attr:`task`, con coste
        :data:`STEP_COST` en los métodos y las inlines, o, para las admisibles, con su coste
        real (0)."""
        return self.admissible if name in ADMISSIBLE else self.task

    @cached_property
    def admissible(self) -> GroundTask:
        actions = tuple(
            action if action.cost == original.cost else replace(action, cost=original.cost)
            for action, original in zip(self.task.actions, self.original, strict=True)
        )
        return replace(self.task, actions=actions)

    def relaxed(self, state: State) -> State:
        """El estado de la composición: el de ``state`` con los ``ok`` de las tareas que no
        están en su red."""
        mask = self.all_ok
        if isinstance(state, HTNState):
            for leaf in leaves(state.network):
                if isinstance(leaf, GroundTaskLeaf):
                    mask &= ~(1 << self.ok_task[leaf.key])
                else:
                    mask &= ~(1 << self.ok_inline[leaf.actions])
        return State(state.facts | mask, state.values)


def _composition(task: HTNTask) -> Composition:
    keys: dict[TaskKey, int] = {}
    inlines: dict[tuple[int, ...], int] = {}
    for key in (*task.primitive, *task.methods):
        keys.setdefault(key, len(keys))
    # Las de la red inicial (la raíz) también: sin métodos, su ok no lo consigue nada.
    networks = [instance.network for instance in task.instances.values()]
    if isinstance(task.init, HTNState):
        networks.append(task.init.network)
    for network in networks:
        for leaf in leaves(network):
            if isinstance(leaf, GroundTaskLeaf):
                keys.setdefault(leaf.key, len(keys))
            else:
                inlines.setdefault(leaf.actions, len(inlines))
    # Las variables auxiliares de los bind que capturan los métodos para sus inlines (y el
    # ?start de las inlines con el tiempo discretizado): en los estados no tienen valor (lo
    # lleva la red), así que la relajación no exige lo que se dice de ellas.
    captured = frozenset(
        i
        for i, term in enumerate(task.variables)
        if term.function.startswith(CAPTURED_PREFIX) or term.function == START_POINT
    )
    first = len(task.facts)
    count = len(keys) + len(inlines)
    done = {key: first + i for key, i in keys.items()}
    done_inline = {key: first + len(keys) + i for key, i in inlines.items()}

    def ok(fact: int) -> int:
        return fact + count

    def done_of(leaf: GroundTaskLeaf | GroundInlineLeaf) -> int:
        return done[leaf.key] if isinstance(leaf, GroundTaskLeaf) else done_inline[leaf.actions]

    names = [
        *(("@done", key) for key in keys),
        *(("@done", ("@inline", tuple(map(str, key)))) for key in inlines),
    ]
    facts = list(task.facts)
    for prefix in ("@done", "@ok"):
        facts += [
            Atom(f"{prefix}{SEPARATOR}{name}", tuple(Constant(arg) for arg in args))
            for _, (name, args) in names
        ]
    realizes: dict[int, int] = {}  # acción → hecho done de su tarea
    for key in task.primitive:
        realizes.update(dict.fromkeys(task.realizing(key), done[key]))
    for inline, fact in done_inline.items():
        realizes.update(dict.fromkeys(inline, fact))
    actions = []
    for action in task.relaxable:
        method = task.instances.get(action.index)
        if method is not None:
            subtasks = {done_of(leaf) for leaf in leaves(method.network)}
            pre = tuple(sorted({*action.pre_facts, *subtasks}))
            fact = done[method.task]
            realized = (fact, ok(fact))
            actions.append(replace(action, pre_facts=pre, add_facts=realized, cost=STEP_COST))
        else:
            whens = task.when_effects.get(action.index)
            if whens is not None:  # los when que se aplican en la búsqueda
                action = replace(
                    action,
                    add_facts=(*action.add_facts, *whens.add_facts),
                    del_facts=(*action.del_facts, *whens.del_facts),
                    numeric=(*action.numeric, *whens.numeric),
                    conditional=(*action.conditional, *whens.conditional),
                )
            realized_task = realizes.get(action.index)  # ninguna, al empezar una durativa
            add = action.add_facts
            if realized_task is not None:
                add = (*add, realized_task, ok(realized_task))
            cost = STEP_COST if action.index in task.inlines else action.cost
            changed = replace(action, add_facts=add, cost=cost)
            if captured and action.index in task.inlines:
                changed = _uncaptured(changed, captured)
            actions.append(changed)
    all_ok = tuple(range(first + count, first + 2 * count))
    goal = tuple(
        Condition((*clause.pos_facts, *all_ok), clause.neg_facts, clause.numeric)
        for clause in task.goal
    )
    values: dict[str, Any] = {f.name: getattr(task, f.name) for f in fields(GroundTask)}
    values.update(
        facts=tuple(facts),
        actions=tuple(actions),
        goal=goal,
        init=State(task.init.facts, task.init.values),
    )
    return Composition(
        GroundTask(**values),
        {key: ok(fact) for key, fact in done.items()},
        {key: ok(fact) for key, fact in done_inline.items()},
        mask_of(all_ok),
        task.actions,
    )


# --- Redes ---------------------------------------------------------------------------------


def eligible(network: GroundNetwork) -> list[Eligible]:
    """Las tareas elegibles de una red, en su orden. Si alguna es inmediata, solo esas."""
    found = list(_firsts(network, ()))
    immediate = [item for item in found if item[1].immediate]
    return immediate or found


def _firsts(network: GroundNetwork, path: tuple[int, ...]) -> Iterator[Eligible]:
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        yield path, network
    elif isinstance(network, GroundSequence):
        if network.children:
            yield from _firsts(network.children[0], (*path, 0))
    elif isinstance(network, GroundOverlap):
        for i, child in enumerate(network.children):
            yield from _firsts(child, (*path, i))
            if not all(isinstance(leaf, GroundRunningLeaf) for leaf in leaves(child)):
                break  # lo siguiente espera a que haya empezado todo lo de este
    else:  # un bloque sin orden, o lo que queda de una tarea con restricciones de tiempo
        for i, child in enumerate(network.children):
            yield from _firsts(child, (*path, i))


def replace_at(network: GroundNetwork, path: tuple[int, ...], sub: GroundNetwork) -> GroundNetwork:
    """La red con lo que hay en ``path`` cambiado por ``sub`` (``EMPTY`` lo quita)."""
    if not path:
        return sub
    assert not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf))
    i = path[0]
    children = list(network.children)
    children[i] = replace_at(children[i], path[1:], sub)
    return rebuilt(network, children)


def immediate_start(network: GroundNetwork) -> GroundNetwork:
    """La red con sus primeras tareas inmediatas."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return network if network.immediate else replace(network, immediate=True)
    if isinstance(network, GroundSequence):
        if not network.children:
            return network
        return GroundSequence((immediate_start(network.children[0]), *network.children[1:]))
    return rebuilt(network, [immediate_start(child) for child in network.children])


def _uncaptured(action: GroundAction, captured: frozenset[int]) -> GroundAction:
    """La acción sin las condiciones numéricas sobre las variables ``captured``."""

    def kept(conditions: tuple[NumericCondition, ...]) -> tuple[NumericCondition, ...]:
        return tuple(c for c in conditions if not variables_of(c.expression) & captured)

    conditional = tuple(
        replace(e, condition=replace(e.condition, numeric=kept(e.condition.numeric)))
        for e in action.conditional
    )
    return replace(action, numeric_pre=kept(action.numeric_pre), conditional=conditional)


def _filled(state: HTNState, leaf: GroundInlineLeaf) -> HTNState:
    """El estado con los valores que ha capturado el método de la inline ``leaf`` (ver
    :meth:`pyplanner.grounding.htn._Builder.add_method`); fuera de la inline, esas variables
    auxiliares no tienen valor."""
    if not leaf.captured:
        return state
    values = list(state.values)
    for variable, value in leaf.captured:
        values[variable] = value
    return HTNState(state.facts, tuple(values), state.network, state.order)


def _with_captured(
    network: GroundNetwork, captured: tuple[tuple[int, float], ...]
) -> GroundNetwork:
    """La red de un método con los valores capturados en sus inlines."""
    if isinstance(network, GroundInlineLeaf):
        return replace(network, captured=captured)
    if isinstance(network, GroundTaskLeaf):
        return network
    return rebuilt(network, [_with_captured(child, captured) for child in network.children])


def _emptied(
    values: tuple[float | None, ...], leaf: GroundTaskLeaf | GroundInlineLeaf
) -> tuple[float | None, ...]:
    """Los valores tras aplicar ``leaf``, sin los que había capturado su método (ver
    :func:`_filled`)."""
    if not isinstance(leaf, GroundInlineLeaf) or not leaf.captured:
        return values
    emptied = list(values)
    for variable, _ in leaf.captured:
        emptied[variable] = None
    return tuple(emptied)


def _ready(action: GroundAction, state: State, methods: Mapping[int, MethodInstance]) -> bool:
    """``True`` si el paso se puede dar: se cumple su precondición y, si es un método que
    captura valores para sus inlines (``methods``: los métodos), están definidos."""
    return _holds(action, state) and (
        not action.numeric
        or action.index not in methods
        or all(a.new_value(state.values) is not None for a in action.numeric)
    )


def _holds(action: GroundAction, state: State) -> bool:
    facts = state.facts
    return (
        facts & action.pre == action.pre
        and not facts & action.neg
        and all(c.holds(state.values) for c in action.numeric_pre)
    )


def _renumbered(action: GroundAction, index: int) -> GroundAction:
    """La acción con otro número de paso (sin volver a calcular sus máscaras)."""
    step = copy.copy(action)
    object.__setattr__(step, "index", index)
    return step


__all__ = ["Composition", "HTNState", "HTNTask", "eligible", "immediate_start", "replace_at"]
