"""La tarea jerárquica con acciones durativas: la red de tareas de HPDL en el tiempo.

Une la búsqueda por progresión (:mod:`pyplanner.grounding.htn_task`) y el motor temporal
(:mod:`pyplanner.grounding.temporal`): el estado lleva la red pendiente y la línea temporal.

**Los pasos.** Una acción durativa son dos: su inicio, que deja su tarea en curso en la red
(:class:`~pyplanner.grounding.htn.GroundRunningLeaf`), y su fin, que la quita. Las acciones sin
duración, los métodos y las inlines son un paso, un instante. Cada paso es un punto de la línea
temporal y va después de los pasos de los que depende, al estilo de POPF: un método, de los que
consiguieron su precondición, y una inline, de los que consiguieron su condición (SIADEX no los
ordena, y puede usar un hecho antes de que exista).

**La red en el tiempo:**

* ``( )``: un elemento empieza cuando ha acabado el anterior;
* ``[ ]``: los elementos se pueden solapar, pero en la búsqueda cada uno empieza cuando ha
  empezado todo lo de los anteriores (SIADEX los recorre en el orden escrito). Ese orden es el
  de la búsqueda, no el del tiempo: si no dependen uno de otro, pueden empezar a la vez;
* ``< >``: los elementos se pueden solapar y se empiezan en cualquier orden;
* las tareas de la red de un método no empiezan antes que el método.

Cada hoja lleva los pasos que no pueden ir después de ella (``after``). No cuentan para comparar
dos redes, como no cuenta la línea temporal para comparar dos estados.

**Sin separación.** Dos pasos que dependen uno de otro pueden coincidir en el tiempo, como en
SIADEX: una acción puede empezar en el instante en que acaba la que consigue su condición. En
PDDL 2.1 tiene que haber una separación entre ellos (``epsilon``). El orden de los pasos que
coinciden es el del plan.
"""

from dataclasses import dataclass, field, fields, replace
from typing import Any, cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn import (
    EMPTY,
    GroundInlineLeaf,
    GroundNetwork,
    GroundPermutation,
    GroundRunningLeaf,
    GroundSequence,
    GroundTaskLeaf,
    HTNGrounding,
    TaskKey,
    rebuilt,
)
from pyplanner.grounding.htn_task import (
    CAPTURED_PREFIX,
    HTNState,
    HTNTask,
    _emptied,
    _filled,
    _with_captured,
)
from pyplanner.grounding.numeric import variables_of
from pyplanner.grounding.task import GroundAction, State
from pyplanner.grounding.temporal import (
    START_SNAP,
    SnapInfo,
    TemporalState,
    TemporalStep,
    TemporalTask,
    Timeline,
    _snap_info,
)


class TemporalHTNState(HTNState, TemporalState):  # type: ignore[misc]  # las dos son State
    """Un estado jerárquico con su línea temporal. Se compara como :class:`HTNState`, sin la
    línea temporal."""

    def __new__(
        cls,
        facts: int,
        values: tuple[float | None, ...] = (),
        network: GroundNetwork = EMPTY,
        order: tuple[int, ...] = (),
        source: "tuple[TemporalTask, State, int] | None" = None,
    ) -> "TemporalHTNState":
        self = cast("TemporalHTNState", super().__new__(cls, facts, values, network, order))
        self._timeline = None
        self._origin = source
        return self

    def __reduce__(self) -> tuple[type["TemporalHTNState"], tuple[Any, ...]]:
        # Solo el estado inicial de la tarea pasa a otros procesos, y su línea está vacía.
        return (TemporalHTNState, (self.facts, self.values, self.network, self.order))


@dataclass(frozen=True)
class TimedStep:
    """Una acción del plan: cuándo empieza y cuánto dura, y su posición entre los pasos."""

    step: TemporalStep
    position: int


@dataclass(frozen=True)
class TemporalHTNTask(HTNTask, TemporalTask):
    """Una tarea HPDL con acciones durativas (ver el módulo).

    Attributes:
        ends: las acciones de fin de cada acción durativa; las de inicio están en
            ``primitive``.
    """

    ends: dict[TaskKey, tuple[int, ...]] = field(default_factory=dict)

    # --- Pasos ------------------------------------------------------------------------------

    @property
    def path_independent(self) -> bool:
        return False  # los estados se comparan sin la línea temporal

    def with_unit_costs(self) -> "TemporalHTNTask":
        """Los pasos que no son métodos ni inlines, a coste 1, también en la relajación."""

        def unit(actions: tuple[GroundAction, ...]) -> tuple[GroundAction, ...]:
            return tuple(replace(a, cost=1.0) if self.is_step(a) else a for a in actions)

        relaxation = unit(self.relaxation_actions)
        return replace(self, actions=unit(self.actions), relaxation_actions=relaxation)

    def options(self, leaf: GroundTaskLeaf | GroundInlineLeaf) -> tuple[int, ...]:
        if isinstance(leaf, GroundRunningLeaf):
            return self.ends[leaf.key]
        return super().options(leaf)

    def realizing(self, key: TaskKey) -> tuple[int, ...]:
        return self.ends.get(key) or self.primitive[key]

    @property
    def relaxable(self) -> tuple[GroundAction, ...]:
        return self.relaxation_actions or self.actions

    def remainder(self, leaf: GroundTaskLeaf | GroundInlineLeaf, action: int) -> GroundNetwork:
        """Al empezar una acción durativa, su tarea queda en curso."""
        if self.snaps[action].kind == START_SNAP:
            assert isinstance(leaf, GroundTaskLeaf)
            return GroundRunningLeaf(leaf.key, ident=leaf.ident)
        return EMPTY

    def transition(self, state: State, action: GroundAction) -> tuple[State | None, float]:
        assert isinstance(state, HTNState)
        cost = self.actions[action.index % len(self.actions)].cost
        found = self._advance(state, action.index)
        if found is None:
            return None, cost
        # La línea temporal solo se comprueba: se vuelve a calcular al expandir el estado.
        after, _ = found
        source = (self, state, action.index)
        return TemporalHTNState(*after, after.network, after.order, source), cost

    def apply(self, state: State, action: GroundAction) -> TemporalState | None:
        return cast("TemporalState | None", self.transition(state, action)[0])

    def recompute_timeline(self, parent: State, state: State, action: int) -> Timeline:
        assert isinstance(parent, HTNState)
        found = self._advance(parent, action)
        assert found is not None, "la línea temporal de un estado ya comprobado es válida"
        return found[1]

    def _advance(self, state: HTNState, index: int) -> tuple[HTNState, Timeline] | None:
        """El estado tras el paso ``index`` y su línea temporal, o ``None`` si no se puede."""
        size = len(self.actions)
        base, k = self.actions[index % size], index // size
        path, leaf = self.locate(state.network, base.index, k)
        timeline = state.timeline if isinstance(state, TemporalState) else Timeline()
        step = len(timeline.earliest)
        instance = self.instances.get(base.index)
        if instance is not None:  # un método: no cambia los hechos
            sub = instance.network
            if base.numeric:
                captured = tuple(
                    (a.variable, cast(float, a.new_value(state.values))) for a in base.numeric
                )
                sub = _with_captured(sub, captured)
            extended = self._extend(timeline, state, state, base.index, None, leaf.after)
            if extended is None:
                return None
            network = advanced(state.network, path, sub, step)
            return HTNState(state.facts, state.values, network, state.order), extended[0]
        view: State = _filled(state, leaf) if isinstance(leaf, GroundInlineLeaf) else state
        found = self._with_whens(base, view)
        if found is None:
            return None
        applied, extra = found
        before = State(view.facts, view.values)
        successor = applied.apply(before)
        if successor is None:
            return None
        successor = self._settled(before, successor, base.index)
        if successor is None:
            return None
        extended = self._extend(timeline, before, successor, base.index, applied, leaf.after)
        if extended is None:
            return None
        new, linear_values = extended
        values = successor.values
        if linear_values:
            updated = list(values)
            for variable, value in linear_values.items():
                updated[variable] = value
            values = tuple(updated)
        network = advanced(state.network, path, self.remainder(leaf, base.index), step)
        order = self._next_order(state, view, base, successor.facts, extra)
        return HTNState(successor.facts, _emptied(values, leaf), network, order), new

    # --- El plan en el tiempo ------------------------------------------------------------------

    def timed_steps(self, plan: tuple[int, ...]) -> tuple[list[TimedStep], float]:
        """Las acciones del plan con su instante y su duración, ordenadas por tiempo, y la
        duración total. El plan tiene que ser válido."""
        state: State = self.init
        for index in plan:
            successor = self.apply(state, self.action_at(index))
            assert successor is not None, "el plan no es aplicable"
            state = successor
        times, makespan = self.step_times(state)
        size = len(self.actions)
        steps: list[TimedStep] = []
        started: dict[int, int] = {}
        for position, index in enumerate(plan, start=1):
            base = self.actions[index % size]
            if not self.is_step(base):
                continue
            durative = self.snaps[base.index].durative
            if durative < 0:
                step = TemporalStep(times[position], base.name, base.args, None)
                steps.append(TimedStep(step, position))
            elif self.snaps[base.index].kind == START_SNAP:
                started[durative] = position
            else:
                begin = started.pop(durative)
                instance = self.durative[durative]
                duration = times[position] - times[begin]
                step = TemporalStep(times[begin], instance.name, instance.args, duration)
                steps.append(TimedStep(step, begin))
        steps.sort(key=lambda item: (item.step.time, item.position))
        return steps, makespan


def temporal_htn_task(grounding: HTNGrounding, temporal: TemporalTask) -> TemporalHTNTask:
    """La tarea de búsqueda de un grounding jerárquico con acciones durativas."""
    values: dict[str, Any] = {f.name: getattr(temporal, f.name) for f in fields(TemporalTask)}
    assert len(temporal.actions) == len(grounding.task.actions)
    control = grounding.control
    init = temporal.init
    order = control.initial_order(init.facts) if control is not None else ()
    values.update(
        init=TemporalHTNState(init.facts, init.values, GroundTaskLeaf(grounding.root), order),
        snaps=tuple(
            _hierarchical_snap(grounding, temporal, action, snap)
            for action, snap in zip(grounding.task.actions, temporal.snaps, strict=True)
        ),
        epsilon=0.0,
    )
    return TemporalHTNTask(
        **values,
        primitive=grounding.primitive,
        methods=grounding.methods,
        instances=grounding.instances,
        inlines=grounding.inlines,
        spelling=grounding.spelling,
        cut=grounding.cut,
        control=control,
        when_effects=grounding.when_effects,
        ends=dict(grounding.ends),
    )


def _hierarchical_snap(
    grounding: HTNGrounding, temporal: TemporalTask, action: GroundAction, snap: SnapInfo
) -> SnapInfo:
    """Lo que lee y escribe un paso, con sus ``when`` que se aplican en la búsqueda y sin las
    variables auxiliares de los ``bind`` que captura un método (su valor va en la red)."""
    whens = grounding.when_effects.get(action.index)
    reads, writes = set(snap.reads), set(snap.writes)
    if whens is not None:
        info = _snap_info(whens, snap.kind, -1, None)
        reads |= set(info.reads)
        writes |= set(info.writes)
    captured = {
        -(i + 1)
        for i, term in enumerate(temporal.variables)
        if term.function.startswith(CAPTURED_PREFIX)
    }
    if captured and temporal.linear is not None:
        symbolic = {-(v + 1) for v in temporal.linear.symbolic}
        read = {-(v + 1) for a in action.numeric for v in variables_of(a.value)}
        if captured & symbolic or (action.index in grounding.instances and read & symbolic):
            raise UnsupportedFeatureError(
                "todavía no se admite un bind en la precondición de un método sobre un valor que "
                "depende de cuándo ocurren las acciones si lo usa una de sus inlines"
            )
    return replace(
        snap,
        reads=tuple(sorted(reads - captured)),
        writes=tuple(sorted(writes - captured)),
    )


# --- La red en el tiempo ----------------------------------------------------------------------


def advanced(
    network: GroundNetwork, path: tuple[int, ...], sub: GroundNetwork, step: int
) -> GroundNetwork:
    """La red tras el paso ``step`` en la tarea de ``path``, de la que queda ``sub``: las
    primeras tareas de ``sub``, o las que iban detrás si no queda nada, no pueden ir antes que
    ese paso."""
    return _advanced(network, path, sub, step)[0]


def _advanced(
    network: GroundNetwork, path: tuple[int, ...], sub: GroundNetwork, step: int
) -> tuple[GroundNetwork, bool]:
    """La red y si todavía hay que decírselo a lo que vaya detrás de ella."""
    if not path:
        if sub == EMPTY:
            return sub, True
        return (sub if isinstance(sub, GroundRunningLeaf) else _preceded(sub, step)), False
    assert not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf))
    i = path[0]
    children = list(network.children)
    children[i], pending = _advanced(children[i], path[1:], sub, step)
    if pending and isinstance(network, GroundSequence) and i + 1 < len(children):
        children[i + 1] = _preceded(children[i + 1], step)
        pending = False
    return rebuilt(network, children), pending


def _preceded(network: GroundNetwork, step: int) -> GroundNetwork:
    """La red con sus primeras tareas detrás del paso ``step``."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return replace(network, after=(*network.after, step))
    if isinstance(network, GroundSequence):
        if not network.children:
            return network
        return GroundSequence((_preceded(network.children[0], step), *network.children[1:]))
    children = tuple(_preceded(child, step) for child in network.children)
    if isinstance(network, GroundPermutation):
        return GroundPermutation(children)  # el orden canónico no depende de los pasos
    return replace(network, children=children)


__all__ = [
    "TemporalHTNState",
    "TemporalHTNTask",
    "TimedStep",
    "advanced",
    "temporal_htn_task",
]
