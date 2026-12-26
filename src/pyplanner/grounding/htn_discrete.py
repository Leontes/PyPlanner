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

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import Any

from pyplanner.grounding.discrete import (
    _TIL_CLOCK,
    ACTION_COST,
    END_SNAP,
    EPSILON,
    INSTANT,
    START_SNAP,
    WAIT,
    WAIT_SNAP,
    WAIT_UNTIL,
    DiscreteTask,
    _round,
)
from pyplanner.grounding.flows import DECIMALS
from pyplanner.grounding.htn import (
    EMPTY,
    PROTECTED,
    SEPARATOR,
    GroundInlineLeaf,
    GroundNetwork,
    GroundRunningLeaf,
    GroundSpan,
    GroundTaskLeaf,
    GroundTimeConstraint,
    HTNGrounding,
    TaskKey,
    leaves,
    rebuilt,
)
from pyplanner.grounding.htn_points import START_POINT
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

#: El margen de una comparación estricta de una restricción de tiempo (como en el motor temporal).
STRICT = EPSILON


@dataclass(frozen=True)
class DiscreteHTNTask(HTNTask, DiscreteTask):
    """Una tarea HPDL con procesos o eventos (ver el módulo).

    Attributes:
        ends: las acciones de fin de cada acción durativa; las de inicio están en
            ``primitive``.
        protected: los literales que puede proteger ``:maintain``: el hecho que dice que está
            protegido y el del literal.
        timings: las restricciones de tiempo de las tareas de las redes (ver
            :attr:`~pyplanner.grounding.htn.GroundTaskLeaf.timing`).
        instance_of: la acción durativa instanciada de cada tarea primitiva durativa.
        start_point: la variable del ``?start`` de las inlines (-1 si no se guarda): el instante
            del método de su tarea compuesta, que la red lleva como un valor capturado.
        wide: las esperas de la tarea ampliada (:meth:`widened`): ``_wait-until`` mira toda la red
            y se ofrece la espera de δ.
    """

    ends: Mapping[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    protected: tuple[tuple[int, int], ...] = ()
    timings: tuple[tuple[GroundTimeConstraint, ...], ...] = ()
    instance_of: Mapping[TaskKey, int] = field(default_factory=dict)
    start_point: int = -1
    wide: bool = False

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

    def remainder(
        self, leaf: GroundTaskLeaf | GroundInlineLeaf, action: int, state: State | None = None
    ) -> GroundNetwork:
        """Al empezar una acción durativa, su tarea queda en curso, con los límites de su fin que
        dan sus restricciones de tiempo (con los valores de ``state``, el de su inicio)."""
        if self.kinds[action] == START_SNAP:
            assert isinstance(leaf, GroundTaskLeaf)
            limits = (0.0, math.inf, 0.0, math.inf)
            if leaf.timing >= 0 and state is not None:
                found = self._limits(leaf.timing, state)
                if found is not None:
                    _, _, end, duration = found
                    limits = (*end, *duration)
            return GroundRunningLeaf(leaf.key, ident=leaf.ident, timing=leaf.timing, limits=limits)
        return EMPTY

    def placed(
        self, leaf: GroundTaskLeaf, sub: GroundNetwork, method: int, state: State | None = None
    ) -> GroundNetwork:
        """Una tarea compuesta con restricciones de tiempo es un intervalo que empieza con su
        método (``state``) y contiene a sus subtareas: tiene que acabar antes de ``deadline`` y
        no acaba antes de ``release``, aunque ya no le quede nada dentro."""
        sub = HTNTask.placed(self, leaf, sub, method, state)
        clock = self._clock(state) if state is not None else None
        if clock is not None and self.start_point >= 0:
            sub = _with_start(sub, (self.start_point, clock))
        if leaf.timing < 0 or state is None or clock is None:
            return sub
        found = self._limits(leaf.timing, state)
        if found is None:
            return sub
        _, _, (low_end, high_end), (low_duration, high_duration) = found
        deadline = min(high_end, clock + high_duration)
        release = max(low_end, clock + low_duration)
        if deadline == math.inf and release <= clock:
            return sub
        return GroundSpan((sub,), deadline=deadline, release=release)

    # --- Restricciones de tiempo (en el reloj) --------------------------------------------------

    def _clock(self, state: State) -> float | None:
        return state.values[self.til_clock] if self.til_clock >= 0 else None

    def _limits(
        self, timing: int, state: State
    ) -> tuple[tuple[float, float], bool, tuple[float, float], tuple[float, float]] | None:
        """Lo que dicen las restricciones ``timing`` evaluadas en ``state``: entre qué instantes
        puede empezar la tarea, si dejan durar 0, y entre qué instantes acaba y entre qué
        duraciones dura. ``None`` si algún valor no está definido (no puede empezar todavía)."""
        start = [-math.inf, math.inf]
        end = [-math.inf, math.inf]
        duration = [0.0, math.inf]
        for constraint in self.timings[timing]:
            value = evaluate(constraint.value, state.values)
            if value is None:
                return None
            target = {"start": start, "end": end, "duration": duration}[
                constraint.variable.lstrip("?")
            ]
            op = constraint.comparator
            if op in (">=", ">", "="):
                target[0] = max(target[0], value + (STRICT if op == ">" else 0.0))
            if op in ("<=", "<", "="):
                target[1] = min(target[1], value - (STRICT if op == "<" else 0.0))
        instant = duration[0] <= 1e-9 <= duration[1] + 1e-9
        return (start[0], start[1]), instant, (end[0], end[1]), (duration[0], duration[1])

    def leaf_ready(self, leaf: GroundTaskLeaf | GroundInlineLeaf, state: State) -> bool:
        """``True`` si sus restricciones de tiempo dejan empezar ya la tarea (o acabar, si está
        en curso). Una acción instantánea empieza y acaba en el mismo instante."""
        clock = self._clock(state)
        if clock is None or not isinstance(leaf, GroundTaskLeaf):
            return True
        if isinstance(leaf, GroundRunningLeaf):
            low_end, high_end, low_duration, high_duration = leaf.limits
            elapsed = self._running_for(leaf, state)
            return low_end - 1e-9 <= clock <= high_end + 1e-9 and (
                elapsed is None or low_duration - 1e-9 <= elapsed <= high_duration + 1e-9
            )
        if leaf.timing < 0:
            return True
        window = self._start_window(leaf.key, leaf.timing, state)
        return window is not None and window[0] - 1e-9 <= clock <= window[1] + 1e-9

    def _start_window(self, key: TaskKey, timing: int, state: State) -> tuple[float, float] | None:
        """Entre qué instantes puede empezar la tarea ``key`` según sus restricciones de tiempo
        (``timing``), evaluadas en ``state``: una acción instantánea acaba cuando empieza, y una
        durativa con duración fija, esa duración después. ``None`` si no puede empezar (un valor
        sin definir, o una instantánea que tiene que durar algo)."""
        found = self._limits(timing, state)
        if found is None:
            return None
        (low, high), instant, (low_end, high_end), (low_duration, high_duration) = found
        if key not in self.primitive:  # una compuesta: su intervalo dura lo que dejan
            return max(low, low_end - high_duration), min(high, high_end - low_duration)
        index = self.instance_of.get(key)
        if index is None:  # instantánea
            return (max(low, low_end), min(high, high_end)) if instant else None
        running = self.durative[index]
        if running.maximums and not running.maximum_bounds:
            high_duration = min(high_duration, *running.maximums)
        if running.minimums and not running.minimum_bounds:
            low_duration = max(low_duration, *running.minimums)
        return max(low, low_end - high_duration), min(high, high_end - low_duration)

    def _running_for(self, leaf: GroundTaskLeaf, state: State) -> float | None:
        """Cuánto lleva en curso la acción durativa de ``leaf`` (su reloj)."""
        index = self.instance_of.get(leaf.key)
        return None if index is None else state.values[self.durative[index].clock]

    def _deadlines_met(self, state: HTNState) -> bool:
        """``False`` si ya ha pasado el instante en que tenía que empezar una tarea de la red que
        no ha empezado, o en que tenía que acabar una acción durativa en curso."""
        clock = self._clock(state)
        if clock is None or not self.timings:
            return True
        for leaf in leaves(state.network):
            if not isinstance(leaf, GroundTaskLeaf) or leaf.timing < 0:
                continue
            if isinstance(leaf, GroundRunningLeaf):
                elapsed = self._running_for(leaf, state)
                if clock > leaf.limits[1] + 1e-9 or (
                    elapsed is not None and elapsed > leaf.limits[3] + 1e-9
                ):
                    return False
                continue
            window = self._start_window(leaf.key, leaf.timing, state)
            if window is not None and clock > window[1] + 1e-9:
                return False
        for span in _spans(state.network):
            if span.release > span.deadline + 1e-9:
                return False  # no puede acabar a tiempo
            if clock > span.deadline + 1e-9:
                return False  # sigue abierto: si se acaba de vaciar, ha acabado tarde
        return True

    def _time_targets(self, state: HTNState) -> list[float]:
        """Cuánto falta para los instantes que importan a las restricciones de tiempo: cuando
        puede empezar una tarea elegible o una a la que puede llevar la descomposición de una
        compuesta de la red (con un plazo, puede que haya que esperar antes de descomponerla),
        cuando tiene que haber empezado una de la red y cuando puede o tiene que acabar una
        acción durativa en curso."""
        clock = self._clock(state)
        if clock is None or not self.timings:
            return []
        found: list[float] = []
        ready = {id(leaf) for _, leaf in eligible(state.network)}
        for leaf in leaves(state.network):
            if not isinstance(leaf, GroundTaskLeaf) or leaf.timing < 0:
                continue
            if isinstance(leaf, GroundRunningLeaf):
                elapsed = self._running_for(leaf, state)
                found += [leaf.limits[0] - clock, leaf.limits[1] - clock]
                if elapsed is not None:
                    found += [leaf.limits[2] - elapsed, leaf.limits[3] - elapsed]
                continue
            window = self._start_window(leaf.key, leaf.timing, state)
            if window is None:
                continue
            low, high = window
            found.append(high - clock)
            if id(leaf) in ready:
                found.append(low - clock)
        for leaf in leaves(state.network):
            if isinstance(leaf, GroundTaskLeaf) and leaf.key in self.methods:
                for key, timing in self._reachable_timings.get(leaf.key, ()):
                    window = self._start_window(key, timing, state)
                    if window is not None:
                        found.append(window[0] - clock)
        for span in _spans(state.network):
            found += [span.deadline - clock, span.release - clock]
        return [t for t in found if 1e-9 < t < math.inf]

    def _released(self, state: HTNState) -> HTNState:
        """El estado sin los intervalos que ya no tienen nada dentro y cuyo ``release`` ha
        llegado: lo que va detrás ya puede empezar."""
        clock = self._clock(state)
        if clock is None:
            return state
        network = _release(state.network, clock)
        if network is state.network:
            return state
        return HTNState(state.facts, state.values, network, state.order)

    def jump_length(self, state: State) -> float | None:
        """Como en :meth:`DiscreteTask.jump_length`, y hasta el siguiente instante que importa a
        las restricciones de tiempo (ver :meth:`_time_targets`)."""
        found = DiscreteTask.jump_length(self, state)
        targets = self._time_targets(state) if isinstance(state, HTNState) else []
        if found is not None:
            targets.append(found)
        return round(min(targets), DECIMALS) if targets else None

    def applicable(self, state: State) -> Iterator[GroundAction]:
        """Los pasos de la red, como en :class:`HTNTask`, y las esperas si algo puede cambiar:
        hasta el siguiente cambio y, si el flujo no es exacto (y ese no se puede calcular), la
        de δ. Con un flujo exacto, esperar δ solo daría estados intermedios en los que no ha
        pasado nada que importe, salvo en la tarea ampliada (:meth:`widened`): puede hacer falta
        retrasar algo un poco (que un evento llegue después de lo que lo necesita antes), sin un
        instante que lo marque, y no tanto como para pasarse de un plazo."""
        yield from HTNTask.applicable(self, state)
        if self.may_wait(state):
            yield self.jump
            active = self._active(state)
            if (active and not self._flow(active).exact) or self._waits_widely:
                yield self.wait

    @property
    def _waits_widely(self) -> bool:
        """Si ``_wait-until`` mira toda la red y se ofrece la espera de δ: en la tarea ampliada
        (ver :meth:`_watched_conditions`)."""
        return self.wide

    def widened(self) -> "DiscreteHTNTask | None":
        """La misma tarea con más esperas: ``_wait-until`` mira toda la red y se ofrece la espera
        de δ (ver :meth:`_watched_conditions`). La búsqueda la usa si agota la cola sin plan (ver
        :func:`pyplanner.search.engine.search`). ``None`` si ya espera así, o con la ablación
        ``second-pass`` (ver :data:`~pyplanner.grounding.discrete.ABLATIONS`)."""
        if self._waits_widely or "second-pass" in self.ablation:
            return None
        return replace(self, wide=True)

    def _watched_conditions(self, state: State) -> set[int]:
        """Las condiciones en las que se fija ``_wait-until``: las de los pasos a los que puede
        llevar la red desde sus tareas elegibles (las acciones, los métodos y las inlines de
        sus descomposiciones) y las de los eventos, cuyos hechos se cumplen y que tienen valor
        (los valores que captura un método para sus inlines no lo tienen en el estado).

        Como en el motor discretizado, que mira las de todas las acciones: esperar sirve para
        llegar a algo que la red todavía no tiene elegible (en una jerarquía que no restringe,
        esperar hasta poder parar el coche antes de elegir pararlo). Mirar toda la red, y la
        espera de δ, multiplican los estados, también con restricciones de tiempo (un plazo que
        el plan sin él ya cumple puede hacer que no salga), y se miran solo las elegibles. A
        cambio, se pierden los planes que tienen que esperar, antes de una acción, a algo que
        pide lo de detrás (abrir, esperar a que el nivel llegue a 1 y cerrar, si una inline
        posterior lo pide), o actuar en cuanto lo de detrás se puede hacer para no pasarse de un
        plazo. Por eso, si la búsqueda agota la cola sin plan, se repite con la tarea ampliada
        (:meth:`widened`), que mira toda la red y espera δ. Los instantes que piden las
        restricciones de tiempo los da :meth:`_time_targets` en las dos.

        Con la ablación ``waits`` (ver :data:`~pyplanner.grounding.discrete.ABLATIONS`), las de
        todas las acciones, como el motor discretizado."""
        assert isinstance(state, HTNState)
        conditions, variables, _ = self._jump_watch
        by_action, events = self._watched_by_action
        facts, values = state.facts, state.values
        groups = list(events)
        if "waits" in self.ablation:
            groups += by_action.values()
            return self._holding(groups, facts, values, variables)
        actions: set[int] = set()
        watched = (
            leaves(state.network)
            if self._waits_widely
            else (leaf for _, leaf in eligible(state.network))
        )
        for leaf in watched:
            if isinstance(leaf, GroundTaskLeaf) and not isinstance(leaf, GroundRunningLeaf):
                actions |= self._reachable.get(leaf.key, frozenset())
            else:
                actions.update(self.options(leaf))
        groups += (by_action[i] for i in actions if i in by_action)
        return self._holding(groups, facts, values, variables)

    @staticmethod
    def _holding(
        groups: list[tuple[int, int, tuple[int, ...]]],
        facts: int,
        values: tuple[float | None, ...],
        variables: Sequence[frozenset[int]],
    ) -> set[int]:
        """Las condiciones numéricas de los grupos cuyos hechos se cumplen y que tienen valor."""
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

    @cached_property
    def _reachable_timings(self) -> dict[TaskKey, frozenset[tuple[TaskKey, int]]]:
        """Por tarea compuesta, las tareas con restricciones de tiempo de las redes a las que
        puede llevar su descomposición, con sus restricciones."""
        direct: dict[TaskKey, set[tuple[TaskKey, int]]] = {}
        calls: dict[TaskKey, set[TaskKey]] = {}
        for key, methods in self.methods.items():
            found = direct.setdefault(key, set())
            for index in methods:
                for leaf in leaves(self.instances[index].network):
                    if isinstance(leaf, GroundTaskLeaf):
                        calls.setdefault(key, set()).add(leaf.key)
                        if leaf.timing >= 0:
                            found.add((leaf.key, leaf.timing))
        reached = {key: set(found) for key, found in direct.items()}
        changed = True
        while changed:
            changed = False
            for key, called in calls.items():
                before = len(reached[key])
                for other in called:
                    reached[key] |= reached.get(other, set())
                changed |= len(reached[key]) != before
        return {key: frozenset(found) for key, found in reached.items() if found}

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
        """``True`` si esperar puede cambiar algo: hay acciones durativas en curso, literales
        temporizados por llegar o procesos activos con algún ritmo distinto de 0 (salvo el
        reloj). Con la red vacía no se espera (el plan acaba con ella), y una tarea inmediata
        entre las primeras tampoco deja esperar."""
        if isinstance(state, HTNState) and (
            state.network == EMPTY or any(leaf.immediate for _, leaf in eligible(state.network))
        ):
            return False  # el plan acaba con la red: no se espera después
        if any(state.facts >> running.running & 1 for running in self.durative):
            return True
        values = state.values
        clock = values[self.til_clock] if self.til_clock >= 0 else None
        if clock is not None and any(t > clock + 1e-9 for t in self.til_times):
            return True  # un literal temporizado que todavía no ha llegado
        if isinstance(state, HTNState) and self._time_targets(state):
            return True  # un instante que importa a una restricción de tiempo
        for i in self._active(state):
            for variable, rate in self.processes[i].rates:
                if variable == self.til_clock:
                    continue  # el reloj siempre avanza: solo cuenta lo que espera a un instante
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
            waited = self._released(HTNState(reached.facts, reached.values, state.network, order))
            if not self._deadlines_met(waited):
                return None, cost, 0.0
            return waited, cost, elapsed
        after, cost = HTNTask.transition(self, state, action)
        if after is None:
            return None, cost, 0.0
        assert isinstance(after, HTNState)
        if base.index in self.instances:
            return self._released(after), cost, 0.0  # un método: un instante
        if not self._deadlines_met(after):  # en su instante, antes de ε: lo que acaba con él
            return None, cost, 0.0
        if base.index in self.inlines and not self.writes(base):
            return self._released(after), cost, 0.0  # una inline sin efectos: un instante
        settled = self.settle(State(after.facts, _round(after.values, state)))
        if settled is None:
            return None, cost, 0.0
        if kind == START_SNAP:
            settled = self._started(state, settled, self.durative[self.durative_of[base.index]])
        timed = self._monitored(state, self.elapse(settled, self.epsilon))
        if timed is None:
            return None, cost, 0.0
        order = after.order if timed.facts == after.facts else self._reordered(after, timed.facts)
        done = self._released(HTNState(timed.facts, timed.values, after.network, order))
        if not self._deadlines_met(done):
            return None, cost, 0.0
        return done, cost, self.epsilon

    def _checked(self, state: State | None) -> State | None:
        """Como en :meth:`DiscreteTask._checked` (las invariantes tras los eventos en cascada),
        y además ningún literal protegido con ``:maintain`` puede dejar de ser cierto: un evento
        que lo borra no se puede evitar, así que el estado no vale."""
        settled = DiscreteTask._checked(self, state)
        if settled is None or not self.protected:
            return settled
        facts = settled.facts
        for flag, atom in self.protected:
            if facts >> flag & 1 and not facts >> atom & 1:
                return None
        return settled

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

    def step_instants(self, plan: Sequence[int]) -> tuple[list[float], dict[int, float]]:
        """El instante de cada paso del plan, también los que no salen en él (los métodos y las
        inlines), y, de cada paso que aplica el método de una tarea con restricciones de tiempo,
        la cota inferior de su fin (la de su intervalo: ver :meth:`placed`). El plan tiene que
        ser válido."""
        state: State = self.init
        time = 0.0
        times: list[float] = []
        bounds: dict[int, float] = {}
        size = len(self.actions)
        for position, index in enumerate(plan):
            base = self.actions[index % size]
            times.append(time)
            if base.index in self.instances and isinstance(state, HTNState):
                _, leaf = self.locate(state.network, base.index, index // size)
                if isinstance(leaf, GroundTaskLeaf) and leaf.timing >= 0:
                    found = self._limits(leaf.timing, state)
                    clock = self._clock(state)
                    if found is not None:
                        _, _, (low_end, _), (low_duration, _) = found
                        start = time if clock is None else clock
                        bounds[position] = max(low_end, start + low_duration)
            successor, _, elapsed = self.timed_transition(state, self.action_at(index))
            assert successor is not None, "el plan no es aplicable"
            time = round(time + elapsed, 9)
            state = successor
        return times, bounds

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
        writing=grounding.writing,
        spelling=grounding.spelling,
        cut=grounding.cut,
        control=grounding.control,
        when_effects=grounding.when_effects,
        ends=dict(grounding.ends),
        protected=_protected(task),
        til_clock=next((i for i, t in enumerate(task.variables) if t.function == _TIL_CLOCK), -1),
        til_times=grounding.til_times,
        timings=grounding.timings,
        instance_of={(r.name, r.args): i for i, r in enumerate(world.durative)},
        start_point=next(
            (i for i, t in enumerate(task.variables) if t.function == START_POINT), -1
        ),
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


def _with_start(network: GroundNetwork, start: tuple[int, float]) -> GroundNetwork:
    """La red de un método con ``start`` (la variable de ``?start`` y el instante del método)
    entre los valores capturados de sus inlines; no entra en sus tareas."""
    if isinstance(network, GroundInlineLeaf):
        return replace(network, captured=(*network.captured, start))
    if isinstance(network, GroundTaskLeaf):
        return network
    return rebuilt(network, [_with_start(child, start) for child in network.children])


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


def _spans(network: GroundNetwork) -> Iterator[GroundSpan]:
    """Los intervalos de las tareas compuestas con restricciones de tiempo de una red."""
    if isinstance(network, GroundSpan):
        yield network
    if not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        for child in network.children:
            yield from _spans(child)


def _release(network: GroundNetwork, clock: float) -> GroundNetwork:
    """La red sin los intervalos vacíos cuyo ``release`` ya ha llegado (la misma, si no hay)."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return network
    if isinstance(network, GroundSpan) and network.children[0] == EMPTY:
        return EMPTY if network.release <= clock + 1e-9 else network
    children = [_release(child, clock) for child in network.children]
    if all(a is b for a, b in zip(children, network.children, strict=True)):
        return network
    return rebuilt(network, children)
