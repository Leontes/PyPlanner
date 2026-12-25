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

**Restricciones de tiempo** (``(<= ?end 10)``). Son aristas de la red temporal, en cualquier
sentido; sus valores se evalúan al empezar la tarea. El inicio y el fin de una acción son los
suyos. Una tarea compuesta es un intervalo que empieza con su método y contiene a sus subtareas:

* sus límites superiores valen para todo lo que hay dentro. Mientras dura, la envuelve en la red
  un :class:`~pyplanner.grounding.htn.GroundSpan`;
* sus límites inferiores pueden alargarla más allá de sus subtareas. Lo que va detrás en ``( )``
  espera a que acabe (en SIADEX, solo a sus subtareas).

**Tareas inmediatas** (``! t``). ``t`` empieza en el instante en que acaba lo anterior, que se
retrasa si hace falta; si lo anterior es un bloque, todo lo último de él acaba a la vez. Cada hoja
lleva las acciones que acaban justo antes (``since``). Los métodos y las inlines, que son
instantes, pasan las suyas, así que una rama de un bloque sin acciones pasa las de antes del
bloque, que solo cuentan si no hay ninguna de dentro (``over``; en SIADEX no habría plan). Al
principio del plan, ``t`` empieza en 0. Detrás de una tarea compuesta que sus restricciones pueden
alargar, empieza cuando acaba el intervalo.

**Instantes guardados** (``(assign (f) ?start)``). ``(f)`` es un punto de la línea temporal y un
desplazamiento (``Timeline.points``), y una restricción que lo usa es una arista con ese punto, así
que se mueven juntos. Vale la última asignación en el orden en que se hacen las tareas; leerlo no
obliga a ir después en el tiempo: ``(<= ?end (f))`` es justo lo contrario.

``?start`` y ``?end`` son los de la acción que los guarda. En una inline, los de la tarea compuesta
que la contiene: empieza con su método y acaba con lo último que hay dentro. Un fin que todavía no
ha llegado es un punto aparte de la línea temporal, que no es un paso. Va detrás de todo lo que hay
dentro y, al quedar vacía la tarea, se ata a su último paso; si sus restricciones la pueden alargar,
no, porque entonces no acaba con él.

**Ventanas.** Lo que consulta un hecho de una ventana tiene que caer en ella: una condición ``over
all``, la acción entera, y las demás, su paso, también la precondición de un método. Esos hechos
no están en el estado: la línea temporal retrasa cada paso hasta la primera ventana en que cabe
(:mod:`pyplanner.grounding.windows`). Los que deciden algo más, o los que cambia también una
acción, van como literales temporizados, que son pasos que se aplican en orden, cuando conviene
(ver :mod:`pyplanner.grounding.htn_windows`).

**Sin separación.** Dos pasos que dependen uno de otro pueden coincidir en el tiempo, como en
SIADEX: una acción puede empezar en el instante en que acaba la que consigue su condición. En
PDDL 2.1 tiene que haber una separación entre ellos (``epsilon``), y VAL la exige. Con efectos
continuos (``#t``) en el dominio, que son de HPDL+ y SIADEX no admite, la tarea deja esa
separación, como en PDDL 2.1. El orden de los pasos que coinciden es el del plan. Las
comparaciones estrictas (``<``) dejan :data:`STRICT` de margen. Sin separación, un efecto que deja
un hecho como estaba no obliga a esperarlo a quien lo consulta después.

**Sin perder planes.** Dos estados iguales con distinta línea temporal son el mismo nodo, y al
descartar uno se puede perder un plan. Si la búsqueda agota la cola tras descartar alguno, el
motor repite con :meth:`TemporalHTNTask.distinguishing`, que compara también lo que la línea
temporal puede decidir más adelante (:meth:`TemporalHTNTask.schedule_key`): entonces, agotar la
cola demuestra que no hay plan.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import islice
from typing import Any, TypeGuard, cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn import (
    EMPTY,
    ROOT,
    GroundInlineLeaf,
    GroundNetwork,
    GroundOverlap,
    GroundRunningLeaf,
    GroundSequence,
    GroundSpan,
    GroundTaskLeaf,
    GroundTimeConstraint,
    HTNGrounding,
    StepBound,
    TaskKey,
    leaves,
    rebuilt,
)
from pyplanner.grounding.htn_points import (
    END_POINT,
    POINTS,
    START_POINT,
    PointRef,
    located,
)
from pyplanner.grounding.htn_task import (
    CAPTURED_PREFIX,
    HTNState,
    HTNTask,
    _emptied,
    _filled,
    _with_captured,
)
from pyplanner.grounding.numeric import Var, variables_of
from pyplanner.grounding.task import Condition, GroundAction, GroundTask, State, mask_of
from pyplanner.grounding.temporal import (
    END_SNAP,
    EPSILON,
    START_SNAP,
    TIL_SNAP,
    Edge,
    SnapInfo,
    TemporalState,
    TemporalStep,
    TemporalTask,
    Timeline,
    _bounds,
    _snap_info,
)
from pyplanner.grounding.windows import Windows
from pyplanner.loader.calendar import Calendar

#: El margen de una comparación estricta de una restricción de tiempo.
STRICT = EPSILON

#: La clave de la línea temporal (``Timeline.changer``) del último paso que ha cambiado algo, en
#: HPDL+: negativa, como las de las variables, pero fuera de ellas.
CHANGES = -(1 << 30)


class TemporalHTNState(HTNState, TemporalState):  # type: ignore[misc]  # las dos son State
    """Un estado jerárquico con su línea temporal. Se compara como :class:`HTNState`, sin la
    línea temporal, y por ``schedule`` (ver :meth:`TemporalHTNTask.distinguishing`)."""

    schedule: tuple[Any, ...]

    def __new__(
        cls,
        facts: int,
        values: tuple[float | None, ...] = (),
        network: GroundNetwork = EMPTY,
        order: tuple[int, ...] = (),
        source: "tuple[TemporalTask, State, int] | None" = None,
        schedule: tuple[Any, ...] = (),
    ) -> "TemporalHTNState":
        self = cast("TemporalHTNState", super().__new__(cls, facts, values, network, order))
        self._timeline = None
        self._origin = source
        self.schedule = schedule
        if schedule:
            self._hash = hash((self._hash, schedule))
        return self

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, TemporalHTNState)
            and self.schedule == other.schedule
        )

    def __hash__(self) -> int:
        return self._hash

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
        timings: las restricciones de tiempo de las tareas de las redes (ver
            :attr:`~pyplanner.grounding.htn.GroundTaskLeaf.timing`).
        exact: si los estados se comparan también por su línea temporal.
        step_windows: las ventanas en las que tiene que caer el paso de cada acción.
        span_windows: las de cada acción durativa entera.
        doubt: por qué agotar la búsqueda no demuestra que no haya plan, por cómo van los hechos
            que cambian con el tiempo (ver :mod:`pyplanner.grounding.htn_windows`).
        stored: las variables que guardan instantes (ver :mod:`pyplanner.grounding.htn_points`).
        calendar: el calendario del problema (``:customization``).
        plus: si es HPDL+ (efectos continuos en el dominio): los pasos que cambian algo van en
            orden total, a ``epsilon``, y ``[ ]`` ordena también en el tiempo (ver el módulo).
    """

    ends: dict[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    timings: tuple[tuple[GroundTimeConstraint, ...], ...] = ()
    exact: bool = False
    step_windows: dict[int, tuple[int, ...]] = field(default_factory=dict)
    span_windows: dict[int, tuple[int, ...]] = field(default_factory=dict)
    doubt: str | None = None
    stored: frozenset[int] = frozenset()
    calendar: Calendar = field(default_factory=Calendar)
    plus: bool = False

    # --- Pasos ------------------------------------------------------------------------------

    @property
    def path_independent(self) -> bool:
        return False  # los estados se comparan sin la línea temporal

    def is_step(self, action: GroundAction) -> bool:
        index = action.index % len(self.actions)
        return self.snaps[index].kind != TIL_SNAP and super().is_step(action)

    def is_timed_literal(self, action: int) -> bool:
        return self.snaps[action % len(self.actions)].kind == TIL_SNAP

    def applicable(self, state: State) -> Iterator[GroundAction]:
        """Como en :class:`HTNTask`, y el siguiente literal temporizado. Con la red vacía, solo
        si no va después del último paso: el plan acaba con él, y lo que pase luego no cuenta
        para el objetivo."""
        yield from super().applicable(state)
        done = (state.facts & self.til_done_mask).bit_count()
        if done < len(self.literals):
            literal = self.actions[self.literals[done]]
            if isinstance(state, HTNState) and state.network == EMPTY:
                timeline = state.timeline if isinstance(state, TemporalState) else Timeline()
                if self.snaps[literal.index].time > max(timeline.earliest) + 1e-9:
                    return
            yield literal

    @cached_property
    def literals(self) -> tuple[int, ...]:
        """Las acciones de los literales temporizados, en el orden de sus instantes."""
        found = [(s.time, i) for i, s in enumerate(self.snaps) if s.kind == TIL_SNAP]
        return tuple(i for _, i in sorted(found))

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

    def remainder(
        self, leaf: GroundTaskLeaf | GroundInlineLeaf, action: int, state: State | None = None
    ) -> GroundNetwork:
        """Al empezar una acción durativa, su tarea queda en curso."""
        if self.snaps[action].kind == START_SNAP:
            assert isinstance(leaf, GroundTaskLeaf)
            return GroundRunningLeaf(leaf.key, ident=leaf.ident, timing=leaf.timing)
        return EMPTY

    def placed(
        self, leaf: GroundTaskLeaf, sub: GroundNetwork, method: int, state: State | None = None
    ) -> GroundNetwork:
        """Con restricciones de tiempo, o si algo de dentro guarda su fin, un intervalo."""
        sub = super().placed(leaf, sub, method)
        if sub == EMPTY or (leaf.timing < 0 and method not in self.storing_end):
            return sub
        return GroundSpan((sub,))

    def transition(self, state: State, action: GroundAction) -> tuple[State | None, float]:
        assert isinstance(state, HTNState)
        cost = self.actions[action.index % len(self.actions)].cost
        found = self._advance(state, action.index)
        if found is None:
            return None, cost
        # La línea temporal solo se comprueba: se vuelve a calcular al expandir el estado.
        after, timeline = found
        source = (self, state, action.index)
        key = self.schedule_key(after.network, timeline) if self.exact else ()
        return TemporalHTNState(*after, after.network, after.order, source, key), cost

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
        timeline = state.timeline if isinstance(state, TemporalState) else Timeline()
        step = len(timeline.earliest)
        if self.is_timed_literal(index):
            return self._literal(state, base, timeline)
        path, leaf = self.locate(state.network, base.index, k)
        pins = (
            *timeline.pins,
            *((step, step, 0.0, w) for w in self.step_windows.get(base.index, ())),
        )
        limits = self._limits(leaf, state.values, timeline.points)
        if limits is None:
            return None  # una restricción de tiempo no está definida
        reads = self.timing_reads[leaf.timing] if _timed(leaf) else ()
        spans = list(_spans(state.network, path))
        edges = [*_starting(leaf, step), *limits.of_relative_start(step)]
        snap = self.snaps[base.index]
        points = timeline.points
        instance = self.instances.get(base.index)
        if instance is not None:  # un método: no cambia los hechos
            behind = _overlapping(state.network, path, (step, 0.0)) if self.plus else state.network
            placed = (
                self.placed(leaf, instance.network, base.index)
                if isinstance(leaf, GroundTaskLeaf)
                else EMPTY
            )
            if base.numeric:
                captured = tuple(
                    (a.variable, cast(float, a.new_value(state.values))) for a in base.numeric
                )
                placed = _with_captured(placed, captured)
            edges += limits.of_interval(step, spans)
            # Su fin es un punto aparte si algo lo nombra antes de que llegue.
            closing = step + 1 if self._names_end(base.index, limits) else -1
            final = step
            begin = 0 if instance.task[0] == ROOT else step  # la red objetivo empieza con el plan
            if closing >= 0:
                edges += limits.of_end(step, closing)
                edges += _inside(closing, spans, 0.0)
                if placed != EMPTY or limits.stretch:
                    final = closing
                else:
                    edges.append((closing, step, 0.0))
                placed = _scoped(placed, self._scope_values(base.index), (begin, closing))
            elif base.index in self.storing:
                placed = _scoped(placed, self._scope_values(base.index), (begin, -1))
            if placed == EMPTY:
                edges += self._not_before_the_literals(state, timeline, step)
                if self._ends_matter:
                    edges += _closed(state.network, path, final)
            extended = self._extend(
                timeline, state, state, base.index, None, edges, reads, pins, points, closing >= 0
            )
            if extended is None:
                return None
            if isinstance(placed, GroundSpan):
                placed = replace(
                    placed,
                    deadline=limits.end[1],
                    length=limits.duration[1],
                    stretched=limits.stretch,
                    anchor=step,
                    closing=closing,
                )
            passed = None
            if closing >= 0 and limits.stretch:
                passed = Passed(((step, 0.0), (closing, 0.0)), ((closing, self.epsilon),))
            elif placed == EMPTY or limits.stretch:
                passed = Passed(
                    ((step, 0.0), *limits.after(step)),
                    limits.since(step, _just_before(leaf), self.epsilon),
                )
            network = advanced(
                behind,
                path,
                preceded(placed, Passed(((step, 0.0),), _just_before(leaf))),
                passed,
            )
            return HTNState(state.facts, state.values, network, state.order), extended[0]
        view: State = _filled(state, leaf) if isinstance(leaf, GroundInlineLeaf) else state
        storing = base.index in self.storing
        if storing and not isinstance(leaf, GroundInlineLeaf):
            view = self._with_scope(view, base.index, snap)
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
        remainder = self.remainder(leaf, base.index)
        own = (step, step)  # el principio y el fin de la acción
        closing = -1
        changing = self.writes(base)
        separation = self.epsilon if changing else 0.0
        behind = state.network
        if self.plus and snap.kind != END_SNAP:  # en [ ], lo de detrás, después del paso
            behind = _overlapping(behind, path, (step, separation))
        if snap.kind == START_SNAP:
            lengths = _bounds(
                self.durative[snap.durative].start_bounds, before.values, self.epsilon
            )
            if lengths is None:
                return None
            low = max(lengths[0], limits.duration[0])
            high = min(lengths[1], limits.duration[1])
            edges += limits.of_start(step, low, high)
            edges += _inside(step, spans, low)
            whole = self.span_windows.get(snap.durative, ())
            pins = (*pins, *((step, -1, low, w) for w in whole))
            if base.index in self.storing_end:  # su fin, que todavía no ha llegado
                closing = step + 1
                own = (step, closing)
                edges += _between(step, closing, low, high)
                edges += _inside(closing, spans, 0.0)
            for node, first, last in limits.relative_end:
                edges += _related(node, step, first - high, last - low)
            assert isinstance(remainder, GroundRunningLeaf)
            remainder = replace(
                remainder,
                limits=(*limits.end, *limits.duration),
                relative=limits.relative_end,
                closing=closing,
            )
        elif snap.kind == END_SNAP:
            assert isinstance(leaf, GroundRunningLeaf)
            first, last, low, high = leaf.limits
            begin = timeline.running[snap.durative][0]
            edges += _between(0, step, first, last)
            edges += _between(begin, step, low, high)
            edges += _inside(step, spans, 0.0)
            own = (begin, step)
            for node, after, before_ in leaf.relative:
                edges += _related(node, step, after, before_)
            if leaf.closing >= 0:
                edges += _related(leaf.closing, step, 0.0, 0.0)
            pins = tuple(
                (i, step, 0.0, w) if i == begin and j < 0 else (i, j, length, w)
                for i, j, length, w in pins
            )
        else:  # una acción sin duración o una inline, que no tiene restricciones
            edges += limits.of_start(step, limits.duration[0], min(0.0, limits.duration[1]))
            edges += _inside(step, spans, 0.0)
            for node, after, before_ in limits.relative_end:
                edges += _related(node, step, after, before_)
        if remainder == EMPTY:
            edges += self._not_before_the_literals(state, timeline, step)
            if self._ends_matter:
                edges += _closed(state.network, path, step)
        if storing:
            if isinstance(leaf, GroundInlineLeaf):
                own = leaf.scope
            stored = self._stored(applied, before.values, points, own)
            if stored is None:
                return None
            points = stored
        extended = self._extend(
            timeline, before, successor, base.index, applied, edges, reads, pins, points,
            closing >= 0, (CHANGES,) if self.plus and changing else (),
        )  # fmt: skip
        if extended is None:
            return None
        new, linear_values = extended
        values = successor.values
        if linear_values:
            updated = list(values)
            for variable, value in linear_values.items():
                updated[variable] = value
            values = tuple(updated)
        done = None
        if remainder == EMPTY:
            # Lo de detrás va después, con la separación si el paso cambia algo, y una tarea
            # inmediata, como mucho a ``epsilon``. Una inline que no la deja es un instante, y
            # pasa lo que acaba justo antes de ella.
            here: tuple[StepBound, ...] = ((step, separation),)
            if isinstance(leaf, GroundInlineLeaf) and not (changing and self.epsilon > 0):
                done = Passed(here, _just_before(leaf))
            else:
                done = Passed(here, ((step, self.epsilon),))
        network = advanced(behind, path, remainder, done)
        order = self._next_order(state, view, base, successor.facts, extra)
        values = _emptied(values, leaf)
        if storing:
            values = tuple(None if i in self.scope_variables else v for i, v in enumerate(values))
        return HTNState(successor.facts, values, network, order), new

    def _not_before_the_literals(
        self, state: HTNState, timeline: Timeline, step: int
    ) -> list[Edge]:
        """Si el paso, que no deja nada en su lugar, es el último de la red, que la red no acabe
        antes del último literal temporizado aplicado: el plan acaba con ella, y el objetivo se
        mira entonces (ver :meth:`applicable`). Si nada de lo de antes llega hasta él, el paso
        va después."""
        done = (state.facts & self.til_done_mask).bit_count() if self.literals else 0
        if not done or next(islice(leaves(state.network), 1, None), None) is not None:
            return []
        time = self.snaps[self.literals[done - 1]].time - 1e-9
        reached = sum(1 for t in timeline.earliest if t >= time)
        literals = sum(1 for k in range(done) if self.snaps[self.literals[k]].time >= time)
        if reached > literals:  # un paso o un fin de la red ya llega
            return []
        return [(0, step, time + 1e-9)]

    def _literal(
        self, state: HTNState, base: GroundAction, timeline: Timeline
    ) -> tuple[HTNState, Timeline] | None:
        """Un literal temporizado: un paso que no es de ninguna tarea."""
        before = State(state.facts, state.values)
        applied = base.apply(before)
        successor = None if applied is None else self._settled(before, applied, base.index)
        if successor is None:
            return None
        extended = self._extend(
            timeline, before, successor, base.index, None, (), (), timeline.pins, timeline.points
        )
        if extended is None:
            return None
        new, linear_values = extended
        values = list(successor.values)
        for variable, value in linear_values.items():
            values[variable] = value
        order = self._next_order(state, before, base, successor.facts, [])
        return HTNState(successor.facts, tuple(values), state.network, order), new

    # --- Instantes guardados ------------------------------------------------------------------

    @cached_property
    def scope_variables(self) -> tuple[int, ...]:
        """Las variables auxiliares de ``?start`` y ``?end``, en ese orden (-1 si no se usa)."""
        index = {term.function: i for i, term in enumerate(self.variables)}
        return index.get(START_POINT, -1), index.get(END_POINT, -1)

    @cached_property
    def storing(self) -> frozenset[int]:
        """Las acciones que guardan instantes, y los métodos con inlines que guardan ``?start`` o
        ``?end``."""
        found = {a.index for a in self.actions if any(n.variable in self.stored for n in a.numeric)}
        found |= {
            index
            for index, instance in self.instances.items()
            if any(
                found & set(leaf.actions)
                for leaf in leaves(instance.network)
                if isinstance(leaf, GroundInlineLeaf)
            )
        }
        return frozenset(found)

    @cached_property
    def storing_end(self) -> frozenset[int]:
        """De :attr:`storing`, los que guardan ``?end``."""
        end = self.scope_variables[1]
        found = {
            i
            for i in self.storing - self.instances.keys()
            if any(end in variables_of(n.value) for n in self.actions[i].numeric)
        }
        found |= {
            i
            for i in self.storing & self.instances.keys()
            if any(
                found & set(leaf.actions)
                for leaf in leaves(self.instances[i].network)
                if isinstance(leaf, GroundInlineLeaf)
            )
        }
        return frozenset(found)

    @cached_property
    def _ends_matter(self) -> bool:
        """Si el fin de alguna tarea compuesta se nombra antes de que llegue."""
        return bool(self.storing_end & self.instances.keys()) or any(
            c.variable == "end" and variables_of(c.value) & self.stored
            for group in self.timings
            for c in group
        )

    def _names_end(self, method: int, limits: "Limits") -> bool:
        """Si el fin de una tarea compuesta tiene que ser un punto de la línea temporal: lo guarda
        una inline de su red, lo limita otro punto, o la alargan sus restricciones y puede
        hacer falta para saber cuándo acaba otra que la contiene, o para que lo que va detrás
        esté de acuerdo en cuándo acaba (una tarea inmediata empieza justo entonces)."""
        if method in self.storing_end or limits.relative_end:
            return True
        return limits.stretch and (self._ends_matter or self._immediate)

    @cached_property
    def _immediate(self) -> bool:
        """Si hay tareas inmediatas (el programa lineal no admite puntos que no son pasos)."""
        return self.linear is None and any(
            leaf.immediate for i in self.instances.values() for leaf in leaves(i.network)
        )

    def _scope_values(self, index: int) -> tuple[tuple[int, float], ...]:
        """Los valores de ``?start`` y ``?end`` en el estado: qué paso es cada uno. No son
        instantes, que están en la línea temporal, pero distinguen dos estados que guardan el
        principio o el fin de cosas distintas."""
        return tuple(
            (variable, float(-1 - 2 * index - i))
            for i, variable in enumerate(self.scope_variables)
            if variable >= 0
        )

    def _with_scope(self, state: State, index: int, snap: SnapInfo) -> State:
        """El estado con ``?start`` y ``?end`` para los efectos de una acción."""
        if snap.kind in (START_SNAP, END_SNAP):  # los dos pasos, los mismos puntos
            index = len(self.actions) + snap.durative
        values = list(state.values)
        for variable, value in self._scope_values(index):
            values[variable] = value
        return State(state.facts, tuple(values))

    def _stored(
        self,
        action: GroundAction,
        values: tuple[float | None, ...],
        points: dict[int, PointRef],
        own: tuple[int, int],
    ) -> dict[int, PointRef] | None:
        """Los instantes guardados tras los efectos de ``action``, que empieza y acaba en los puntos
        ``own``; ``None`` si alguno no está definido."""
        known = {**points}
        for variable, node in zip(self.scope_variables, own, strict=True):
            known[variable] = (node, 0.0)
        result = {**points}
        for effect in action.numeric:
            if effect.variable not in self.stored:
                continue
            found = located(effect.value, values, known)
            if found is None:
                return None
            if effect.op != "assign":  # desplazado
                current = located(Var(effect.variable), values, known)
                if current is None:
                    return None
                sign = 1.0 if effect.op == "increase" else -1.0
                found = (current[0], current[1] + sign * found[1])
            result[effect.variable] = found
        return result

    def _limits(
        self,
        leaf: GroundTaskLeaf | GroundInlineLeaf,
        values: tuple[float | None, ...],
        points: dict[int, PointRef],
    ) -> "Limits | None":
        """Lo que piden las restricciones de tiempo de una tarea que empieza, con sus valores en
        este momento; ``None`` si alguno no está definido."""
        if not _timed(leaf):
            return UNLIMITED
        found = {"start": (0.0, math.inf), "end": (0.0, math.inf), "duration": (0.0, math.inf)}
        relative: dict[str, list[tuple[int, float, float]]] = {"start": [], "end": []}
        for constraint in self.timings[leaf.timing]:
            point = located(constraint.value, values, points)
            if point is None:
                return None
            node, value = point
            low, high = (-math.inf, math.inf) if node else found[constraint.variable]
            if constraint.comparator in ("=", ">=", ">"):
                low = max(low, value + (STRICT if constraint.comparator == ">" else 0.0))
            if constraint.comparator in ("=", "<=", "<"):
                high = min(high, value - (STRICT if constraint.comparator == "<" else 0.0))
            if node:
                relative[constraint.variable].append((node, low, high))
            else:
                found[constraint.variable] = (low, high)
        return Limits(
            **found,
            relative_start=tuple(relative["start"]),
            relative_end=tuple(relative["end"]),
        )

    @cached_property
    def timing_reads(self) -> tuple[tuple[int, ...], ...]:
        """Las variables que leen las restricciones de cada tarea (como en ``SnapInfo``), salvo
        los instantes guardados, que no ordenan nada."""
        return tuple(
            tuple(sorted({-(v + 1) for c in group for v in variables_of(c.value) - self.stored}))
            for group in self.timings
        )

    # --- Estados que se distinguen por su línea temporal ---------------------------------------

    def distinguishing(self) -> GroundTask | None:
        """La misma tarea con los estados comparados también por su línea temporal (``None`` si
        ya lo están o si depende de un programa lineal)."""
        if self.exact or self.linear is not None:
            return None
        return replace(self, exact=True)

    def unsolvability_caveat(self, lost_paths: bool) -> str | None:
        if self.doubt is not None:
            return f"sin plan, pero no se demuestra que no lo haya: {self.doubt}"
        return None if self.exact else super().unsolvability_caveat(lost_paths)

    def schedule_key(self, network: GroundNetwork, timeline: Timeline) -> tuple[Any, ...]:
        """Todo lo que la línea temporal puede decidir más adelante: qué pasos se pueden volver a
        nombrar (los últimos que han cambiado o leído cada hecho o variable, los inicios de lo
        que está en curso, los que llevan las hojas de la red y los que tienen que caer en una
        ventana) y la distancia mínima entre cada dos de ellos, que resume el resto de la red
        temporal. Dos estados iguales con la misma clave tienen los mismos planes por delante.

        Un paso que no se puede mover, como los literales temporizados, es solo su instante."""
        earliest, out = timeline.earliest, timeline.out
        numbers: dict[int, int] = {}

        def number(step: int) -> int | float:
            if any(j == 0 and -w <= earliest[step] + 1e-9 for j, w in out[step]) or step == 0:
                return earliest[step]  # float: un instante; int: un paso
            return numbers.setdefault(step, len(numbers))

        def moving(key: int) -> bool:
            return key < 0 or not self.til_done_mask >> key & 1

        roles: list[Any] = [
            (key, number(step)) for key, step in sorted(timeline.changer.items()) if moving(key)
        ]
        roles += [(index, number(run[0])) for index, run in sorted(timeline.running.items())]
        for leaf in leaves(network):
            if isinstance(leaf, GroundRunningLeaf):
                roles.append([(number(i), low, high) for i, low, high in leaf.relative])
                roles.append(number(leaf.closing) if leaf.closing >= 0 else None)
            elif isinstance(leaf, GroundInlineLeaf):
                roles.append([number(i) if i >= 0 else None for i in leaf.scope])
            roles.append([(number(i), w) for i, w in leaf.after])
            roles.append([(number(i), w, i in leaf.over) for i, w in leaf.since])
        for span in _all_spans(network):
            roles.append(number(span.anchor))
            if span.closing >= 0:
                roles.append(number(span.closing))
        for variable, (node, offset) in sorted(timeline.points.items()):
            roles.append((variable, number(node), offset))
        for start, end, length, index in sorted(
            timeline.pins, key=lambda pin: (pin[3], earliest[pin[0]], pin[2])
        ):
            roles.append((index, number(start), number(end) if end >= 0 else None, length))
        for key, readers in sorted(timeline.readers.items()):
            if moving(key):
                ordered = sorted(readers, key=lambda i: (earliest[i], numbers.get(i, i)))
                roles.append((key, [number(i) for i in ordered]))
        steps = list(numbers)
        distances = []
        for step in steps:
            # Por caminos que no pasan por el origen, y por el origen, con los más tempranos.
            reached = {step: 0.0}
            pending = [step]
            origin = -math.inf
            while pending:
                node = pending.pop()
                for successor, weight in out[node]:
                    time = reached[node] + weight
                    if successor == 0:
                        origin = max(origin, time)
                    elif time > reached.get(successor, -math.inf) + 1e-9:
                        reached[successor] = time
                        pending.append(successor)
            row = (max(reached.get(j, -math.inf), origin + earliest[j]) for j in steps)
            distances.append(
                (round(earliest[step], 6), round(origin, 6), *(round(d, 6) for d in row))
            )
        return (_frozen(roles), tuple(distances))

    # --- El plan en el tiempo ------------------------------------------------------------------

    def tightened(self, plan: tuple[int, ...]) -> tuple[int, ...]:
        """El mismo plan sin dejar pasar el tiempo de más: cada literal temporizado se aplica solo
        cuando el paso siguiente no se puede dar sin él, salvo los que van antes del último paso
        (el plan acaba con él, y el objetivo se mira entonces). Si así no sale, ``plan``."""
        if not self.literals:
            return plan
        state: State = self.init
        steps = [index for index in plan if not self.is_timed_literal(index)]
        literal = [self.is_timed_literal(index) for index in plan]
        last = max((k for k, is_literal in enumerate(literal) if not is_literal), default=0)
        before_last = sum(literal[:last])
        found: list[int] = []
        used = 0
        while steps or not self.is_goal(state):
            successor = None
            ready = len(steps) > 1 or used >= before_last
            if steps and ready and any(a.index == steps[0] for a in self.applicable(state)):
                successor = self.apply(state, self.action_at(steps[0]))
            if successor is not None:
                found.append(steps.pop(0))
            else:
                if used == len(self.literals):
                    return plan
                successor = self.apply(state, self.actions[self.literals[used]])
                if successor is None:
                    return plan
                found.append(self.literals[used])
                used += 1
            state = successor
        return tuple(found)

    def written_date(self, instant: float) -> str | None:
        """La fecha de un instante, en el formato del calendario (``None`` si no lo tiene)."""
        date = self.calendar.date(instant)
        if date is None or self.calendar.format is None:
            return None
        return date.strftime(self.calendar.format)

    def timed_steps(self, plan: tuple[int, ...]) -> tuple[list[TimedStep], float]:
        """Las acciones del plan con su instante y su duración, ordenadas por tiempo, y la
        duración total: hasta que acaba la última. El plan tiene que ser válido."""
        state: State = self.init
        nodes = [0]  # el punto de cada paso: si se guardan instantes, hay puntos que no son pasos
        for index in plan:
            timeline = state.timeline if isinstance(state, TemporalState) else Timeline()
            nodes.append(len(timeline.earliest))
            successor = self.apply(state, self.action_at(index))
            assert successor is not None, "el plan no es aplicable"
            state = successor
        instants, _ = self.step_times(state)
        times = [instants[node] for node in nodes]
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
        ends = (item.step.time + (item.step.duration or 0.0) for item in steps)
        return steps, max(ends, default=0.0)

    def step_instants(self, plan: tuple[int, ...]) -> tuple[list[float], dict[int, float]]:
        """El instante de cada paso del plan, también los que no salen en él (los métodos, las
        inlines y los literales temporizados), y, de cada paso que aplica el método de una tarea
        compuesta, la cota inferior de su fin: la de ``?end``, la de su inicio más la de
        ``?duration`` y las que la cuentan desde otros puntos. Si su fin es un punto de la línea
        temporal (lo nombra algo: ver :meth:`_names_end`), su instante, que pueden retrasar
        también las restricciones de otras tareas que lo consultan a través de un instante
        guardado. El plan tiene que ser válido."""
        state: State = self.init
        nodes: list[int] = []
        limits_at: dict[int, Limits] = {}
        closings: dict[int, int] = {}
        size = len(self.actions)
        for position, index in enumerate(plan):
            timeline = state.timeline if isinstance(state, TemporalState) else Timeline()
            nodes.append(len(timeline.earliest))
            base = self.actions[index % size]
            if base.index in self.instances and isinstance(state, HTNState):
                _, leaf = self.locate(state.network, base.index, index // size)
                limits = self._limits(leaf, state.values, timeline.points)
                if limits is not None:
                    if limits is not UNLIMITED:
                        limits_at[position] = limits
                    if self._names_end(base.index, limits):
                        closings[position] = len(timeline.earliest) + 1  # ver _advance
            successor = self.apply(state, self.action_at(index))
            assert successor is not None, "el plan no es aplicable"
            state = successor
        instants, _ = self.step_times(state)
        times = [instants[node] for node in nodes]
        bounds: dict[int, float] = {}
        for position, limits in limits_at.items():
            low = max(limits.end[0], times[position] + limits.duration[0])
            for node, earliest, _ in limits.relative_end:
                low = max(low, instants[node] + earliest)
            bounds[position] = low
        for position, closing in closings.items():
            bounds[position] = max(bounds.get(position, -math.inf), instants[closing])
        return times, bounds


def temporal_htn_task(
    grounding: HTNGrounding, temporal: TemporalTask, separation: float = 0.0
) -> TemporalHTNTask:
    """La tarea de búsqueda de un grounding jerárquico con acciones durativas. Sin efectos
    continuos en el dominio, los pasos que dependen uno de otro van a ``separation`` (0, como
    en SIADEX); con ellos, es HPDL+, con la separación de PDDL 2.1 (ver el módulo)."""
    if separation < 0:
        raise ValueError("la separación entre pasos no puede ser negativa")
    values: dict[str, Any] = {f.name: getattr(temporal, f.name) for f in fields(TemporalTask)}
    assert len(temporal.actions) == len(grounding.task.actions)
    if temporal.linear is not None and any(
        variables_of(constraint.value) & temporal.linear.symbolic
        for group in grounding.timings
        for constraint in group
    ):
        raise UnsupportedFeatureError(
            "todavía no se admite una restricción de tiempo con un valor que depende de cuándo "
            "ocurren las acciones"
        )
    stored = frozenset(
        i for i, term in enumerate(temporal.variables) if term.function in grounding.points
    )
    control = grounding.control
    init = temporal.init
    order = control.initial_order(init.facts) if control is not None else ()
    values.update(
        init=TemporalHTNState(
            init.facts,
            init.values,
            GroundTaskLeaf(grounding.root, since=((0, 0.0),)),  # detrás del principio del plan
            order,
        ),
        snaps=tuple(
            _hierarchical_snap(grounding, temporal, action, snap)
            for action, snap in zip(grounding.task.actions, temporal.snaps, strict=True)
        ),
        epsilon=temporal.epsilon if grounding.continuous else separation,
    )
    values.update(_by_windows(grounding, temporal))
    return TemporalHTNTask(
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
        ends=dict(grounding.ends),
        timings=grounding.timings,
        doubt=grounding.doubt,
        stored=stored,
        calendar=grounding.calendar,
        plus=grounding.continuous,
    )


def _by_windows(grounding: HTNGrounding, temporal: TemporalTask) -> dict[str, Any]:
    """Los campos de la tarea sin las condiciones sobre los hechos que van por sus intervalos,
    y en qué ventanas tiene que caer cada paso y cada acción durativa."""
    index = temporal.fact_index
    known = {index[atom]: found for atom, found in grounding.windows.items() if atom in index}
    if not known:
        return {}
    conditions: list[Condition | GroundAction] = list(temporal.actions)
    conditions += [d.invariant[0] for d in temporal.durative if d.invariant]
    both = {f for item in conditions for f in _consulted(item)[0]}
    both &= {f for item in conditions for f in _consulted(item)[1]}
    known = {f: replace(w, fact=f) if f in both else w for f, w in known.items()}
    numbers: dict[Windows, int] = {}
    mask = mask_of(known)

    def wanted(condition: Condition | GroundAction) -> tuple[int, ...]:
        positive, negative = _consulted(condition)
        needed = [known[f] for f in positive if f in known]
        needed += [known[f].complement() for f in negative if f in known]
        return tuple(sorted({numbers.setdefault(item, len(numbers)) for item in needed}))

    def without(facts: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(f for f in facts if not mask >> f & 1)

    def action(item: GroundAction) -> GroundAction:
        return replace(item, pre_facts=without(item.pre_facts), neg_facts=without(item.neg_facts))

    span_windows = {}
    durative = []
    for i, instance in enumerate(temporal.durative):
        clauses = instance.invariant
        if clauses:
            # Están en todas las cláusulas: en 'over all' solo van por sus intervalos los literales
            # que hay que cumplir siempre (ver pyplanner.grounding.htn_windows).
            span_windows[i] = wanted(clauses[0])
            clauses = tuple(
                Condition(without(c.pos_facts), without(c.neg_facts), c.numeric) for c in clauses
            )
        durative.append(replace(instance, invariant=clauses))
    step_windows = {}
    for item, snap in zip(temporal.actions, temporal.snaps, strict=True):
        whole = set(span_windows.get(snap.durative, ()))
        needed = tuple(w for w in wanted(item) if w not in whole)
        if needed:
            step_windows[item.index] = needed
    return {
        "actions": tuple(map(action, temporal.actions)),
        "relaxation_actions": tuple(map(action, temporal.relaxation_actions)),
        "durative": tuple(durative),
        "windows": tuple(numbers),
        "step_windows": step_windows,
        "span_windows": {i: found for i, found in span_windows.items() if found},
    }


def _consulted(condition: Condition | GroundAction) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Los hechos que una condición, o la de una acción, pide ciertos y los que pide falsos."""
    facts = condition.pre_facts if isinstance(condition, GroundAction) else condition.pos_facts
    return facts, condition.neg_facts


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
    points = {
        -(i + 1)
        for i, term in enumerate(temporal.variables)
        if term.function in POINTS or term.function in grounding.points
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
        reads=tuple(sorted(reads - captured - points)),  # copiar un instante no ordena nada
        writes=tuple(sorted(writes - captured)),
    )


# --- Restricciones de tiempo --------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """Entre qué valores tienen que estar el inicio, el fin y la duración de una tarea."""

    start: tuple[float, float] = (0.0, math.inf)
    end: tuple[float, float] = (0.0, math.inf)
    duration: tuple[float, float] = (0.0, math.inf)
    #: Su inicio y su fin, contados desde otros puntos: entre cuánto y cuánto después de cada uno.
    relative_start: tuple[tuple[int, float, float], ...] = ()
    relative_end: tuple[tuple[int, float, float], ...] = ()

    @property
    def stretch(self) -> bool:
        """Si una tarea compuesta puede acabar después que sus subtareas para cumplirlas."""
        return (
            self.end[0] > 0
            or self.duration[0] > 0
            or any(low > -math.inf for _, low, _ in self.relative_end)
        )

    def of_relative_start(self, step: int) -> Iterator[Edge]:
        for node, low, high in self.relative_start:
            yield from _related(node, step, low, high)

    def of_end(self, step: int, closing: int) -> Iterator[Edge]:
        """Lo que piden al fin ``closing`` de una tarea compuesta que empieza en ``step``."""
        yield from _between(step, closing, *self.duration)
        yield from _between(0, closing, *self.end)
        for node, low, high in self.relative_end:
            yield from _related(node, closing, low, high)

    def of_start(self, step: int, low: float, high: float) -> Iterator[Edge]:
        """Lo que piden al empezar en ``step`` una acción que dura entre ``low`` y ``high``."""
        if low > high:
            yield (0, 0, math.inf)  # no se puede
            return
        yield from _between(0, step, *self.start)
        yield from _between(0, step, self.end[0] - high, self.end[1] - low)

    def of_interval(self, step: int, spans: Iterable[GroundSpan]) -> Iterator[Edge]:
        """Lo que piden al empezar en ``step`` una tarea compuesta: que quepa un fin, entre lo
        que le piden sus límites inferiores y lo que dejan los superiores, los suyos y los de los
        intervalos que la contienen."""
        yield from _between(0, step, *self.start)
        lower = [(step, self.duration[0]), (0, self.end[0])]
        upper = [(step, self.duration[1]), (0, self.end[1])]
        for span in spans:
            upper += [(span.anchor, span.length), (0, span.deadline)]
        for i, low in lower:
            for j, high in upper:
                if high < math.inf:
                    yield (i, j, low - high)

    def after(self, step: int) -> tuple[StepBound, ...]:
        """Los límites inferiores del fin de una tarea compuesta que empieza en ``step``."""
        return tuple(b for b in ((step, self.duration[0]), (0, self.end[0])) if b[1] > 0)

    def since(
        self, step: int, before: tuple[StepBound, ...], epsilon: float = 0.0
    ) -> tuple[StepBound, ...]:
        """Cuándo acaba, como tarde, una tarea compuesta sin acciones, o alargada: con lo que la
        precede (``before``) o, si se puede alargar, con sus límites superiores (más
        ``epsilon``, lo que puede ir detrás una tarea inmediata)."""
        if not self.stretch:
            return before
        bounds = ((step, self.duration[1] + epsilon), (0, self.end[1] + epsilon))
        return tuple(b for b in bounds if b[1] < math.inf)


UNLIMITED = Limits()


def _timed(leaf: GroundTaskLeaf | GroundInlineLeaf) -> TypeGuard[GroundTaskLeaf]:
    """``True`` si es una tarea con restricciones de tiempo que todavía no ha empezado."""
    return (
        isinstance(leaf, GroundTaskLeaf)
        and leaf.timing >= 0
        and not isinstance(leaf, GroundRunningLeaf)
    )


def _between(i: int, j: int, low: float, high: float) -> Iterator[Edge]:
    """``low ≤ t_j − t_i ≤ high``."""
    if low > 0:
        yield (i, j, low)
    if high < math.inf:
        yield (j, i, -high)


def _related(i: int, j: int, low: float, high: float) -> Iterator[Edge]:
    """Como :func:`_between`, entre dos puntos que pueden ir en cualquier orden."""
    if low > -math.inf:
        yield (i, j, low)
    if high < math.inf:
        yield (j, i, -high)


def _starting(leaf: GroundTaskLeaf | GroundInlineLeaf, step: int) -> Iterator[Edge]:
    """Lo que pone la red al empezar una tarea en ``step``: detrás de lo que la precede y, si es
    inmediata, justo detrás."""
    for i, weight in leaf.after:
        yield (i, step, weight)
    if leaf.immediate:
        for i, weight in _just_before(leaf):
            yield (step, i, -weight)


def _just_before(leaf: GroundTaskLeaf | GroundInlineLeaf) -> tuple[StepBound, ...]:
    """Lo que acaba justo antes de una tarea que empieza. Lo de antes del elemento que la precede
    (``over``) le llega por sus ramas sin acciones, y solo cuenta si no hay nada más."""
    return tuple(bound for bound in leaf.since if bound[0] not in leaf.over) or leaf.since


def _inside(step: int, spans: Iterable[GroundSpan], remaining: float) -> Iterator[Edge]:
    """El paso, y lo que le queda (``remaining``), dentro de los intervalos que lo contienen."""
    for span in spans:
        if span.length < math.inf:
            yield (step, span.anchor, remaining - span.length)
        if span.deadline < math.inf:
            yield (step, 0, remaining - span.deadline)
        if span.closing >= 0:
            yield (step, span.closing, remaining)


def _closed(network: GroundNetwork, path: tuple[int, ...], last: int) -> Iterator[Edge]:
    """Si la tarea de ``path`` era lo último que quedaba de las que la contienen, sus fines no van
    después del punto ``last``, salvo el de una que se puede alargar."""
    for span in reversed(list(_spans(network, path))):
        if sum(1 for _ in leaves(span)) > 1:
            return
        if span.closing >= 0:
            if not span.stretched:
                yield (span.closing, last, 0.0)
            last = span.closing


# --- La red en el tiempo ----------------------------------------------------------------------


@dataclass(frozen=True)
class Passed:
    """Lo que sabe de los pasos anteriores lo que va detrás de una tarea: los que no pueden ir
    después, y con cuánto (``after``), y los que acaban justo antes (``since``)."""

    after: tuple[StepBound, ...]
    since: tuple[StepBound, ...]


def _scoped(
    network: GroundNetwork, values: tuple[tuple[int, float], ...], scope: tuple[int, int]
) -> GroundNetwork:
    """La red de un método con el principio y el fin de su tarea en sus inlines."""
    if isinstance(network, GroundInlineLeaf):
        return replace(network, captured=(*network.captured, *values), scope=scope)
    if isinstance(network, GroundTaskLeaf):
        return network
    return rebuilt(network, [_scoped(child, values, scope) for child in network.children])


def _spans(network: GroundNetwork, path: tuple[int, ...]) -> Iterator[GroundSpan]:
    """Los intervalos que contienen la tarea de ``path``."""
    for i in path:
        assert not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf))
        if isinstance(network, GroundSpan):
            yield network
        network = network.children[i]


def _all_spans(network: GroundNetwork) -> Iterator[GroundSpan]:
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return
    if isinstance(network, GroundSpan):
        yield network
    for child in network.children:
        yield from _all_spans(child)


def advanced(
    network: GroundNetwork, path: tuple[int, ...], sub: GroundNetwork, passed: Passed | None
) -> GroundNetwork:
    """La red con ``sub`` en el lugar de la tarea de ``path``, y con ``passed`` en lo que va
    detrás de ella en el ``( )`` más cercano que tenga algo detrás."""
    return _advanced(network, path, sub, passed)[0]


def _advanced(
    network: GroundNetwork, path: tuple[int, ...], sub: GroundNetwork, passed: Passed | None
) -> tuple[GroundNetwork, Passed | None]:
    """La red y lo que todavía hay que decir a lo que vaya detrás de ella."""
    if not path:
        return sub, passed
    assert not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf))
    i = path[0]
    children = list(network.children)
    children[i], passed = _advanced(children[i], path[1:], sub, passed)
    if passed is not None:
        if isinstance(network, GroundSequence) and i + 1 < len(children):
            children[i + 1] = preceded(children[i + 1], passed)
            children[i + 2 :] = [_past(child, passed) for child in children[i + 2 :]]
            passed = None
        elif isinstance(network, GroundSpan) and network.stretched:
            # Lo de detrás va justo detrás del intervalo, no de lo que hay dentro.
            passed = Passed(passed.after, ())
    return rebuilt(network, children), passed


def _overlapping(network: GroundNetwork, path: tuple[int, ...], bound: StepBound) -> GroundNetwork:
    """La red con ``bound`` en las primeras tareas del elemento siguiente de cada ``[ ]`` que
    contiene la tarea de ``path``: en HPDL+, lo de detrás en ``[ ]`` empieza después de los pasos
    de lo de delante, salvo los fines de las durativas. En la búsqueda ya va después."""
    if not path:
        return network
    assert not isinstance(network, (GroundTaskLeaf, GroundInlineLeaf))
    i = path[0]
    children = list(network.children)
    children[i] = _overlapping(children[i], path[1:], bound)
    if isinstance(network, GroundOverlap) and i + 1 < len(children):
        children[i + 1] = preceded(children[i + 1], Passed((bound,), ()))
    return replace(network, children=tuple(children))


def preceded(network: GroundNetwork, passed: Passed) -> GroundNetwork:
    """La red con sus primeras tareas detrás de ``passed``."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return replace(
            network, after=(*network.after, *passed.after), since=(*network.since, *passed.since)
        )
    if isinstance(network, GroundSequence):
        if not network.children:
            return network
        first, *rest = network.children
        return GroundSequence((preceded(first, passed), *(_past(c, passed) for c in rest)))
    # El orden canónico de un bloque no depende de los pasos.
    return replace(network, children=tuple(preceded(c, passed) for c in network.children))


def _past(network: GroundNetwork, passed: Passed) -> GroundNetwork:
    """La red con ``passed.since`` como lo que va antes del elemento que la precede."""
    if not passed.since:
        return network
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return replace(network, over=(*network.over, *(i for i, _ in passed.since)))
    if isinstance(network, GroundSequence):
        if not network.children:
            return network
        return GroundSequence((_past(network.children[0], passed), *network.children[1:]))
    return replace(network, children=tuple(_past(c, passed) for c in network.children))


def _frozen(value: Any) -> Any:
    return tuple(map(_frozen, value)) if isinstance(value, (list, tuple)) else value


__all__ = [
    "Limits",
    "Passed",
    "TemporalHTNState",
    "TemporalHTNTask",
    "TimedStep",
    "advanced",
    "temporal_htn_task",
]
