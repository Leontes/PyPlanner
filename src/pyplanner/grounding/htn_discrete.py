"""La tarea jerárquica con procesos y eventos: la red de tareas de HPDL sobre el tiempo
discretizado.

Une la búsqueda por progresión (:mod:`pyplanner.grounding.htn_task`) y el motor de PDDL+
(:mod:`pyplanner.grounding.discrete`): el estado lleva la red pendiente y el estado del motor
discretizado (los hechos y los valores, con los relojes de las acciones durativas en curso).

**Los procesos y los eventos son del mundo**, no del agente: no son tareas ni pasos de la red, y
actúan solos. La jerarquía solo decide las acciones.

**Los pasos.** Los de la red (acciones, inicios y fines de las acciones durativas, métodos e
inlines) y dos esperas, como en el motor discretizado: ``_wait``, de δ, y ``_wait-until``, hasta
el siguiente cambio.

* El tiempo puede pasar **entre dos pasos cualesquiera** (esperas implícitas). Una inline cuya
  condición todavía no se cumple es «esperar hasta que se cumpla»: la búsqueda espera y la
  aplica después.
* **No se espera si no va a cambiar nada:** sin acciones durativas en curso ni procesos activos
  que cambien algún valor (con un ritmo distinto de 0).
* Una **acción** (o el inicio o el fin de una durativa) y una **inline con efectos** dejan pasar
  ε detrás, como las acciones del motor discretizado: VAL no admite dos acciones en el mismo
  instante, y el plan aplanado (con las inlines con efectos como acciones) se valida con VAL.
  Los **métodos** y las inlines sin efectos son un instante, sin separación.
* Tras cada cambio del estado, los **eventos** se disparan en cascada y se comprueban las
  invariantes de las acciones durativas en curso (:meth:`DiscreteTask.settle`).
* Una acción durativa deja su tarea en curso en la red al empezar
  (:class:`~pyplanner.grounding.htn.GroundRunningLeaf`), y su fin la quita. Lo que va detrás en
  ``( )`` espera a que acabe; en ``[ ]``, puede ir mientras dura.

**Coste:** el del motor discretizado (1/64 por acción y lo que avanza cada espera); los métodos y
las inlines no cuestan.

**El plan** son las acciones con su instante y su duración, más la descomposición. Las esperas no
salen: el tiempo de cada acción ya dice cuánto se ha esperado.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import Any, cast

from pyplanner.grounding.discrete import (
    ACTION_COST,
    END_SNAP,
    INSTANT,
    START_SNAP,
    WAIT,
    WAIT_SNAP,
    WAIT_UNTIL,
    DiscreteTask,
    _round,
)
from pyplanner.grounding.htn import (
    EMPTY,
    PROTECTED,
    SEPARATOR,
    GroundInlineLeaf,
    GroundNetwork,
    GroundRunningLeaf,
    GroundTaskLeaf,
    HTNGrounding,
    TaskKey,
    leaves,
)
from pyplanner.grounding.htn_task import (
    Composition,
    HTNState,
    HTNTask,
    _composition,
    eligible,
)
from pyplanner.grounding.htn_temporal import TimedStep
from pyplanner.grounding.numeric import evaluate
from pyplanner.grounding.task import Condition, GroundAction, GroundTask, State
from pyplanner.grounding.temporal import TemporalStep
from pyplanner.loader.ast import Atom


@dataclass(frozen=True)
class DiscreteHTNTask(HTNTask, DiscreteTask):
    """Una tarea HPDL con procesos o eventos (ver el módulo).

    Attributes:
        ends: las acciones de fin de cada acción durativa; las de inicio están en
            ``primitive``.
        protected: los literales que puede proteger ``:maintain``: el hecho que dice que está
            protegido y el del literal.
    """

    ends: Mapping[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    protected: tuple[tuple[int, int], ...] = ()

    # --- Pasos ------------------------------------------------------------------------------

    def is_step(self, action: GroundAction) -> bool:
        return self.kinds[action.index % len(self.actions)] != WAIT_SNAP and super().is_step(action)

    def outside_network(self, action: int) -> bool:
        return self.kinds[action % len(self.actions)] == WAIT_SNAP

    def options(self, leaf: GroundTaskLeaf | GroundInlineLeaf) -> tuple[int, ...]:
        if isinstance(leaf, GroundRunningLeaf):
            return self.ends[leaf.key]
        return super().options(leaf)

    def realizing(self, key: TaskKey) -> tuple[int, ...]:
        return self.ends.get(key) or self.primitive[key]

    def remainder(self, leaf: GroundTaskLeaf | GroundInlineLeaf, action: int) -> GroundNetwork:
        """Al empezar una acción durativa, su tarea queda en curso."""
        if self.kinds[action] == START_SNAP:
            assert isinstance(leaf, GroundTaskLeaf)
            return GroundRunningLeaf(leaf.key, ident=leaf.ident, timing=leaf.timing)
        return EMPTY

    def applicable(self, state: State) -> Iterator[GroundAction]:
        """Los pasos de la red, como en :class:`HTNTask`, y las esperas si algo puede cambiar:
        hasta el siguiente cambio y, si el flujo no es exacto (y ese no se puede calcular), la
        de δ. Con un flujo exacto, esperar δ solo daría estados intermedios en los que no ha
        pasado nada que importe."""
        yield from HTNTask.applicable(self, state)
        if self.may_wait(state):
            yield self.jump
            active = self._active(state)
            if active and not self._flow(active).exact:
                yield self.wait

    def _watched_conditions(self, state: State) -> set[int]:
        """Las condiciones en las que se fija ``_wait-until``: las de los pasos a los que puede
        llevar la red desde sus tareas elegibles (las acciones, los métodos y las inlines de
        sus descomposiciones) y las de los eventos, cuyos hechos se cumplen y que tienen valor
        (los valores que captura un método para sus inlines no lo tienen en el estado).

        Como en el motor discretizado, que mira las de todas las acciones: esperar sirve para
        llegar a algo que la red todavía no tiene elegible (en una jerarquía que no restringe,
        esperar hasta poder parar el coche antes de elegir pararlo)."""
        assert isinstance(state, HTNState)
        conditions, variables, _ = self._jump_watch
        by_action, events = self._watched_by_action
        facts, values = state.facts, state.values
        groups = list(events)
        actions: set[int] = set()
        for _, leaf in eligible(state.network):
            if isinstance(leaf, GroundTaskLeaf) and not isinstance(leaf, GroundRunningLeaf):
                actions |= self._reachable.get(leaf.key, frozenset())
            else:
                actions.update(self.options(leaf))
        groups += (by_action[i] for i in actions if i in by_action)
        return {
            i
            for pos, neg, indices in groups
            if facts & pos == pos and not facts & neg
            for i in indices
            if all(values[v] is not None for v in variables[i])
        }

    @cached_property
    def _reachable(self) -> dict[TaskKey, frozenset[int]]:
        """Por tarea, las acciones a las que puede llevar: las de una primitiva, y los métodos
        de una compuesta con todo lo de sus redes (inlines y lo de sus tareas)."""
        direct: dict[TaskKey, set[int]] = {}
        calls: dict[TaskKey, set[TaskKey]] = {}
        for key, actions in self.primitive.items():
            direct.setdefault(key, set()).update(actions)
            direct[key].update(self.ends.get(key, ()))
        for key, methods in self.methods.items():
            found = direct.setdefault(key, set())
            for index in methods:
                found.add(index)
                for leaf in leaves(self.instances[index].network):
                    if isinstance(leaf, GroundInlineLeaf):
                        found.update(leaf.actions)
                    else:
                        calls.setdefault(key, set()).add(leaf.key)
        reached = {key: set(found) for key, found in direct.items()}
        changed = True
        while changed:
            changed = False
            for key, called in calls.items():
                before = len(reached[key])
                for other in called:
                    reached[key] |= reached.get(other, set())
                changed |= len(reached[key]) != before
        return {key: frozenset(found) for key, found in reached.items()}

    def lift_helpful(self, state: State, helpful: frozenset[int]) -> frozenset[int]:
        """Las acciones útiles de la proyección (las que reducen lo que falta) solo son pasos si
        la red las tiene elegibles: también lo son los métodos aplicables cuya descomposición
        puede llevar a alguna."""
        if not helpful:
            return helpful
        size = len(self.actions)
        lifted = set(helpful)
        for step in self.applicable(state):
            reach = self._method_reach.get(step.index % size)
            if reach is not None and reach & helpful:
                lifted.add(step.index)
        return frozenset(lifted)

    @cached_property
    def _method_reach(self) -> dict[int, frozenset[int]]:
        """Por método, las acciones a las que puede llevar su red (ver :attr:`_reachable`)."""
        reach: dict[int, frozenset[int]] = {}
        for index, instance in self.instances.items():
            found: set[int] = set()
            for leaf in leaves(instance.network):
                if isinstance(leaf, GroundInlineLeaf):
                    found.update(leaf.actions)
                else:
                    found |= self._reachable.get(leaf.key, frozenset())
            reach[index] = frozenset(found)
        return reach

    @cached_property
    def _watched_by_action(
        self,
    ) -> tuple[dict[int, tuple[int, int, tuple[int, ...]]], list[tuple[int, int, tuple[int, ...]]]]:
        """Por acción con condiciones numéricas, y por evento: sus hechos (positivos y
        negativos) y los índices en :attr:`_jump_watch` de sus condiciones numéricas."""
        conditions, _, _ = self._jump_watch
        index = {condition: i for i, condition in enumerate(conditions)}

        def group(action: GroundAction) -> tuple[int, int, tuple[int, ...]]:
            return (action.pre, action.neg, tuple(index[n] for n in action.numeric_pre))

        by_action = {a.index: group(a) for a in self.actions if a.numeric_pre}
        return by_action, [group(e) for e in self.events if e.numeric_pre]

    def may_wait(self, state: State) -> bool:
        """``True`` si esperar puede cambiar algo: hay acciones durativas en curso o procesos
        activos con algún ritmo distinto de 0. Con la red vacía no se espera (el plan acaba
        con ella), y una tarea inmediata entre las primeras tampoco deja esperar."""
        if isinstance(state, HTNState) and (
            state.network == EMPTY or any(leaf.immediate for _, leaf in eligible(state.network))
        ):
            return False  # el plan acaba con la red: no se espera después
        if any(state.facts >> running.running & 1 for running in self.durative):
            return True
        values = state.values
        for i in self._active(state):
            for _, rate in self.processes[i].rates:
                value = evaluate(rate, values)
                if value is None or value != 0:
                    return True
        return False

    def transition(self, state: State, action: GroundAction) -> tuple[State | None, float]:
        successor, cost, _ = self.timed_transition(state, action)
        return successor, cost

    def timed_transition(
        self, state: State, action: GroundAction
    ) -> tuple[HTNState | None, float, float]:
        """El sucesor, el coste del paso y el tiempo que pasa (ver el módulo)."""
        assert isinstance(state, HTNState)
        base = self.actions[action.index % len(self.actions)]
        kind = self.kinds[base.index]
        if kind == WAIT_SNAP:
            reached, elapsed = DiscreteTask.step(self, state, base)  # con la red: ver jump
            if reached is None:
                return None, base.cost, 0.0
            cost = elapsed if base.index == self.jump.index else base.cost
            order = self._reordered(state, reached.facts)
            return HTNState(reached.facts, reached.values, state.network, order), cost, elapsed
        after, cost = HTNTask.transition(self, state, action)
        if after is None or base.index in self.instances:
            return cast("HTNState | None", after), cost, 0.0
        assert isinstance(after, HTNState)
        if base.index in self.inlines and not self._changes_state(base):
            return after, cost, 0.0  # una inline sin efectos: un instante
        settled = self.settle(State(after.facts, _round(after.values, state)))
        if settled is None:
            return None, cost, 0.0
        if kind == START_SNAP:
            settled = self._started(state, settled, self.durative[self.durative_of[base.index]])
        timed = self._monitored(state, self.elapse(settled, self.epsilon))
        if timed is None:
            return None, cost, 0.0
        order = after.order if timed.facts == after.facts else self._reordered(after, timed.facts)
        return HTNState(timed.facts, timed.values, after.network, order), cost, self.epsilon

    def settle(self, state: State | None) -> State | None:
        """Como en :meth:`DiscreteTask.settle` (los eventos en cascada y las invariantes), y
        además ningún literal protegido con ``:maintain`` puede dejar de ser cierto: un evento
        que lo borra no se puede evitar, así que el estado no vale."""
        settled = DiscreteTask.settle(self, state)
        if settled is None or not self.protected:
            return settled
        facts = settled.facts
        for flag, atom in self.protected:
            if facts >> flag & 1 and not facts >> atom & 1:
                return None
        return settled

    def _changes_state(self, action: GroundAction) -> bool:
        return bool(
            action.add_facts
            or action.del_facts
            or action.numeric
            or action.conditional
            or action.index in self.when_effects
        )

    def _reordered(self, state: HTNState, facts: int) -> tuple[int, ...]:
        """El orden de los hechos (ver :attr:`HTNState.order`) cuando los cambian los eventos:
        los que siguen ciertos, en su orden, y detrás los que se han hecho ciertos."""
        control = self.control
        if control is None or not control.ordered_mask or facts == state.facts:
            return state.order
        kept = [i for i in state.order if facts >> i & 1]
        new = facts & ~state.facts & control.ordered_mask
        return (*kept, *(i for i in range(new.bit_length()) if new >> i & 1))

    def is_goal(self, state: State) -> bool:
        return HTNTask.is_goal(self, state)

    # --- Heurística ---------------------------------------------------------------------------

    @cached_property
    def _relaxed_world(self) -> GroundTask:
        return self.world_relaxation()

    @property
    def relaxable(self) -> tuple[GroundAction, ...]:
        """Las acciones de la composición relajada: la espera, con los ritmos de los procesos
        (ver :meth:`DiscreteTask.world_relaxation`)."""
        return self._relaxed_world.actions

    @cached_property
    def composition(self) -> Composition:
        """La composición relajada, con los eventos como reglas relajadas."""
        found = _composition(self)
        rules = self._relaxed_world.monitor_rules
        return replace(found, task=replace(found.task, monitor_rules=rules))

    # --- Plan -------------------------------------------------------------------------------

    def tightened(self, plan: tuple[int, ...]) -> tuple[int, ...]:
        return plan

    def written_date(self, instant: float) -> str | None:
        return None

    def timed_steps(self, plan: Sequence[int]) -> tuple[list[TimedStep], float]:
        """Las acciones del plan con su instante y su duración, ordenadas por tiempo, y la
        duración total: hasta que acaba la última. El plan tiene que ser válido."""
        state: State = self.init
        time = 0.0
        steps: list[TimedStep] = []
        started: dict[int, tuple[float, int]] = {}
        for position, index in enumerate(plan, start=1):
            action = self.action_at(index)
            base = self.actions[index % len(self.actions)]
            successor, _, elapsed = self.timed_transition(state, action)
            assert successor is not None, "el plan no es aplicable"
            if self.is_step(base):
                kind = self.kinds[base.index]
                durative = self.durative_of[base.index]
                if kind == START_SNAP:
                    started[durative] = (time, position)
                elif kind == END_SNAP:
                    begin, at = started.pop(durative)
                    instance = self.durative[durative]
                    step = TemporalStep(begin, instance.name, instance.args, time - begin)
                    steps.append(TimedStep(step, at))
                else:
                    steps.append(
                        TimedStep(TemporalStep(time, base.name, base.args, None), position)
                    )
            time = round(time + elapsed, 9)
            state = successor
        steps.sort(key=lambda item: (item.step.time, item.position))
        ends = (item.step.time + (item.step.duration or 0.0) for item in steps)
        return steps, max(ends, default=0.0)

    def schedule(self, plan: Sequence[int]) -> tuple[list[TemporalStep], float]:
        steps, makespan = self.timed_steps(plan)
        return [item.step for item in steps], makespan

    def check(self, plan: Sequence[int], delta: float) -> str | None:
        """Simula el plan con esperas de como mucho ``delta`` (ver
        :meth:`DiscreteTask.check`), con los pasos de la red en su sitio."""
        fine = replace(self, delta=delta)
        state: State = self.init
        for step, index in enumerate(plan, start=1):
            action = self.action_at(index)
            base = self.actions[index % len(self.actions)]
            if self.kinds[base.index] == WAIT_SNAP:
                successor, _, remaining = self.timed_transition(state, base)
                middle: State | None = State(state.facts, state.values)
                while middle is not None and successor is not None:
                    piece = fine.wait_length(middle)
                    if piece >= remaining - 1e-9:
                        break  # el final es el de la búsqueda
                    middle = fine.elapse(middle, piece)
                    remaining = round(remaining - piece, 9)
                if middle is None or successor is None:
                    return f"paso {step}: con δ = {delta:g}, la espera rompe una invariante"
                state = successor
                continue
            if not any(a.index == index for a in fine.applicable(state)):
                return f"paso {step}: con δ = {delta:g}, {action} no es aplicable"
            successor = fine.timed_transition(state, action)[0]
            if successor is None:
                return f"paso {step}: con δ = {delta:g}, {action} rompe una invariante"
            state = successor
        if not self.is_goal(state):
            return f"con δ = {delta:g}, el plan no alcanza el objetivo"
        return None


def discrete_htn_task(grounding: HTNGrounding) -> DiscreteHTNTask:
    """La tarea de búsqueda de un grounding jerárquico con procesos o eventos."""
    world = grounding.world
    assert world is not None
    task = grounding.task
    actions: list[GroundAction] = []
    kinds: list[int] = []
    durative_of: list[int] = []
    for action in task.actions:
        snap = grounding.snaps.get(action.name)
        if snap is None:
            kinds.append(INSTANT)
            durative_of.append(-1)
        else:
            kinds.append(END_SNAP if snap[1] else START_SNAP)
            durative_of.append(world.instance_of[(snap[0], action.args)])
        free = action.index in grounding.instances or action.index in grounding.inlines
        actions.append(action if free else replace(action, cost=ACTION_COST))
    for name in (WAIT_UNTIL, WAIT):  # la espera de δ, la última
        actions.append(GroundAction(len(actions), name, (), (), (), (), cost=grounding.delta))
        kinds.append(WAIT_SNAP)
        durative_of.append(-1)
    running = [r.running for r in world.durative]
    goal = tuple(
        Condition(clause.pos_facts, tuple(sorted({*clause.neg_facts, *running})), clause.numeric)
        for clause in task.goal
    )
    values: dict[str, Any] = {f.name: getattr(task, f.name) for f in fields(GroundTask)}
    values.update(actions=tuple(actions), goal=goal)
    found = DiscreteHTNTask(
        **values,
        delta=grounding.delta,
        processes=world.processes,
        events=world.events,
        durative=world.durative,
        kinds=tuple(kinds),
        durative_of=tuple(durative_of),
        metric_is_makespan=grounding.makespan_metric,
        primitive=grounding.primitive,
        methods=grounding.methods,
        instances=grounding.instances,
        inlines=grounding.inlines,
        spelling=grounding.spelling,
        cut=grounding.cut,
        control=grounding.control,
        when_effects=grounding.when_effects,
        ends=dict(grounding.ends),
        protected=_protected(task),
    )
    # Los relojes empiezan en 0, y los eventos que se cumplen al principio se disparan en el
    # instante 0 (como en el motor discretizado).
    initial = list(task.init.values)
    for instance in world.durative:
        if initial[instance.clock] is None:
            initial[instance.clock] = 0.0
    settled = found.settle(State(task.init.facts, _round(tuple(initial))))
    control = grounding.control
    if settled is None:
        notes = (
            *found.notes,
            "el estado inicial rompe una invariante o sus eventos no se detienen",
        )
        settled, found = task.init, replace(found, goal=(), notes=notes)
    order = control.initial_order(settled.facts) if control is not None else ()
    init = HTNState(settled.facts, settled.values, GroundTaskLeaf(grounding.root), order)
    return replace(found, init=init)


def _protected(task: GroundTask) -> tuple[tuple[int, int], ...]:
    """Los literales que puede proteger ``:maintain``, con el hecho que dice que lo está (ver
    :meth:`pyplanner.grounding.htn._Builder.protect`)."""
    prefix = f"{PROTECTED}{SEPARATOR}"
    index = task.fact_index
    found = []
    for i, fact in enumerate(task.facts):
        if fact.predicate.startswith(prefix):
            atom = index.get(Atom(fact.predicate[len(prefix) :], fact.args))
            if atom is not None:
                found.append((i, atom))
    return tuple(found)
