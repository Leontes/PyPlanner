"""Planes: representación, validación interna y salida en formato IPC o JSON.

El formato IPC (una acción por línea, ``(accion arg1 arg2)``) es el que leen VAL y el resto
de herramientas de la comunidad. En un plan temporal cada línea lleva además el tiempo de
inicio y la duración, con seis decimales: ``12.010000: (accion arg1 arg2) [20.000000]``. Un plan
jerárquico (HPDL) va en el formato de la competición jerárquica, con su descomposición (ver
:mod:`pyplanner.plan.htn`). El JSON sigue el esquema de
:mod:`pyplanner.schema` (``"kind": "plan"``) y es el que usará el proyecto en el que se
integre el planificador.
"""

import json
from dataclasses import dataclass, replace
from typing import Any

from pyplanner.grounding import GroundTask
from pyplanner.grounding.discrete import DiscreteTask
from pyplanner.grounding.htn_discrete import DiscreteHTNTask
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.grounding.htn_temporal import TemporalHTNTask
from pyplanner.grounding.preferences import final_state
from pyplanner.grounding.temporal import TemporalTask
from pyplanner.plan.htn import (
    Decomposition,
    Instants,
    decompose,
    instants_lines,
    instants_of,
    ipc_lines,
)
from pyplanner.schema import SCHEMA_VERSION


@dataclass(frozen=True)
class PlanStep:
    """Una acción del plan: nombre del esquema y argumentos.

    En un plan temporal lleva también su tiempo de inicio y su duración (``None`` en las
    acciones instantáneas) y, si la tarea tiene un calendario (HPDL), las fechas en que empieza
    y acaba.
    """

    name: str
    args: tuple[str, ...]
    time: float | None = None
    duration: float | None = None
    start_date: str | None = None
    end_date: str | None = None

    def __str__(self) -> str:
        return f"({' '.join([self.name, *self.args])})"

    def to_ipc(self) -> str:
        """La línea del plan en formato IPC: en un plan con tiempo, su instante y su duración con
        seis decimales (con tres, un instante como 5,477226 cambiaría lo que se cumple en él)."""
        if self.time is None:
            return str(self)
        line = f"{self.time:.6f}: {self}"
        return line if self.duration is None else f"{line} [{self.duration:.6f}]"


@dataclass(frozen=True)
class Plan:
    """Un plan para una tarea: secuencial, o temporal si tiene ``makespan``."""

    domain: str
    problem: str
    steps: tuple[PlanStep, ...]
    cost: float
    #: Valor de la métrica del problema (``None`` si no la hay o los costes no la representan).
    metric: float | None = None
    #: ``True`` si el coste es el número de acciones (sin métrica que sirva de coste).
    unit_cost: bool = True
    #: Duración total de un plan temporal (``None`` en uno secuencial).
    makespan: float | None = None
    #: Instancias de preferencias del objetivo y de las restricciones que incumple
    #: (``nombre arg1 arg2``).
    violated: tuple[str, ...] = ()
    #: Cómo se descompone la red objetivo en un plan jerárquico (``None`` en los demás).
    decomposition: Decomposition | None = None
    #: En un plan jerárquico con tiempo, los instantes de su descomposición: los métodos, los
    #: fines de las tareas compuestas y las inlines (ver :mod:`pyplanner.plan.htn`).
    instants: Instants | None = None

    @property
    def is_temporal(self) -> bool:
        return self.makespan is not None

    @classmethod
    def from_indices(cls, task: GroundTask, indices: tuple[int, ...]) -> "Plan":
        """Construye el plan a partir de índices de acciones de ``task``.

        En una tarea temporal, los índices son pasos (inicios, fines y acciones
        instantáneas) y el plan se construye con su planificación en el tiempo. En una con
        procesos y eventos (PDDL+), además esperas, que no salen en el plan. En una
        jerárquica, también métodos e inlines, que no salen en el plan pero dan su
        descomposición; los nombres van con su grafía declarada.
        """
        if isinstance(task, HTNTask):
            return cls._hierarchical(task, indices)
        if isinstance(task, TemporalTask | DiscreteTask):
            scheduled, makespan = task.schedule(indices)
            makespan = _clean(makespan)
            temporal_metric = makespan if task.metric_is_makespan else None
            temporal_violated: tuple[str, ...] = ()
            preferences = task.preferences
            if preferences is not None:
                # La métrica de las preferencias y, con su peso, la duración (que no está
                # en los costes).
                final = final_state(task, indices)
                value = preferences.metric(task, indices, final)
                value += task.metric_time_weight * makespan
                offset = task.metric_offset
                temporal_metric = (
                    _clean(task.metric_sign * (offset + value))
                    if task.metric_is_cost and offset is not None
                    else None
                )
                temporal_violated = tuple(preferences.violated(task, indices, final))
            return cls(
                domain=task.domain_name,
                problem=task.problem_name,
                steps=tuple(
                    PlanStep(
                        s.name,
                        s.args,
                        _clean(s.time),
                        None if s.duration is None else _clean(s.duration),
                    )
                    for s in scheduled
                ),
                cost=len(scheduled),
                metric=temporal_metric,
                makespan=makespan,
                violated=temporal_violated,
            )
        preferences = task.preferences
        if preferences is None:
            actions = [task.actions[i] for i in indices]
            cost = sum(a.cost for a in actions)
            metric = cost
            violated: list[str] = []
        else:
            # Sin la fase final de las preferencias; el coste es la contribución de las
            # acciones a la métrica, y la métrica suma además las preferencias incumplidas.
            actions = [task.actions[i] for i in preferences.plan_actions(indices)]
            cost = _clean(sum(a.cost - preferences.step_cost for a in actions))
            final = final_state(task, indices)
            metric = _clean(preferences.metric(task, indices, final))
            violated = preferences.violated(task, indices, final)
        offset = task.metric_offset
        return cls(
            domain=task.domain_name,
            problem=task.problem_name,
            steps=tuple(PlanStep(a.name, a.args) for a in actions),
            cost=cost,
            metric=(
                _clean(task.metric_sign * (offset + metric))
                if task.metric_is_cost and offset is not None
                else None
            ),
            unit_cost=not task.metric_is_cost,
            violated=tuple(violated),
        )

    @classmethod
    def _hierarchical(cls, task: HTNTask, indices: tuple[int, ...]) -> "Plan":
        if isinstance(task, TemporalHTNTask | DiscreteHTNTask):
            return cls._temporal_hierarchical(task, indices)
        shown = task.shown
        actions = [a for a in (task.action_at(i) for i in indices) if task.is_step(a)]
        cost = sum(a.cost for a in actions)
        offset = task.metric_offset
        return cls(
            domain=shown(task.domain_name),
            problem=shown(task.problem_name),
            steps=tuple(PlanStep(shown(a.name), tuple(map(shown, a.args))) for a in actions),
            cost=cost,
            metric=(
                _clean(task.metric_sign * (offset + cost))
                if task.metric_is_cost and offset is not None
                else None
            ),
            unit_cost=not task.metric_is_cost,
            decomposition=decompose(task, indices),
        )

    @classmethod
    def _temporal_hierarchical(
        cls, task: "TemporalHTNTask | DiscreteHTNTask", indices: tuple[int, ...]
    ) -> "Plan":
        shown = task.shown
        indices = task.tightened(indices)
        timed, makespan = task.timed_steps(indices)
        makespan = _clean(makespan)
        decomposition = decompose(task, indices)
        # La descomposición da los identificadores en el orden de los pasos, y el plan va en el
        # del tiempo.
        order = sorted(range(len(timed)), key=lambda i: timed[i].position)
        idents = dict(zip(order, decomposition.actions, strict=True))
        times, bounds = task.step_instants(indices)
        ends = {
            idents[i]: item.step.time + (item.step.duration or 0.0) for i, item in enumerate(timed)
        }
        found = instants_of(decomposition, times, bounds, ends)
        instants = Instants(
            {ident: _clean(value) for ident, value in found.methods.items()},
            {ident: _clean(value) for ident, value in found.ends.items()},
            {ident: _clean(value) for ident, value in found.inlines.items()},
        )
        # El plan acaba con su red, también con lo que va detrás de la última acción: una inline
        # que espera (al objetivo, por ejemplo), un método o una tarea compuesta que alargan sus
        # restricciones. Un comprobador mira ahí el objetivo.
        makespan = max(
            [
                makespan,
                *instants.methods.values(),
                *instants.ends.values(),
                *instants.inlines.values(),
            ]
        )
        steps = []
        for item in timed:
            start, duration = item.step.time, item.step.duration
            steps.append(
                PlanStep(
                    shown(item.step.name),
                    tuple(map(shown, item.step.args)),
                    _clean(start),
                    None if duration is None else _clean(duration),
                    task.written_date(start),
                    None if duration is None else task.written_date(start + duration),
                )
            )
        return cls(
            domain=shown(task.domain_name),
            problem=shown(task.problem_name),
            steps=tuple(steps),
            cost=len(timed),
            metric=makespan if task.metric_is_makespan else None,
            makespan=makespan,
            decomposition=replace(
                decomposition, actions=tuple(idents[i] for i in range(len(timed)))
            ),
            instants=instants,
        )

    def __len__(self) -> int:
        return len(self.steps)

    def to_ipc(self) -> str:
        """El plan en formato IPC, con el coste (y la métrica) en comentarios finales. En un
        plan temporal, el comentario da la duración total en lugar del coste."""
        lines = [step.to_ipc() for step in self.steps]
        if self.decomposition is not None:
            if not self.is_temporal:
                lines = [" ".join([step.name, *step.args]) for step in self.steps]
            lines = list(ipc_lines(self.decomposition, lines))
            if self.instants is not None:
                lines += instants_lines(self.decomposition, self.instants)
        if self.makespan is not None:
            lines.append(f"; makespan = {_number(self.makespan)}")
        else:
            unit = " (unit cost)" if self.unit_cost else ""
            lines.append(f"; cost = {_number(self.cost)}{unit}")
        if self.metric is not None:
            lines.append(f"; metric = {_number(self.metric)}")
        if self.violated:
            lines.append(f"; violated preferences: {', '.join(self.violated)}")
        idents = self.decomposition.actions if self.decomposition is not None else ()
        for i, step in enumerate(self.steps):
            if step.start_date is not None:
                ident = f"{idents[i]} " if idents else ""
                end = "" if step.end_date is None else f" - {step.end_date}"
                lines.append(f"; {ident}{step} {step.start_date}{end}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """El plan como documento JSON (``"kind": "plan"``)."""
        document: dict[str, Any] = {
            "version": SCHEMA_VERSION,
            "kind": "plan",
            "domain": self.domain,
            "problem": self.problem,
            "cost": _number(self.cost),
        }
        if self.metric is not None:
            document["metric"] = _number(self.metric)
        if self.makespan is not None:
            document["makespan"] = _number(self.makespan)
        if self.violated:
            document["violated"] = list(self.violated)
        steps = []
        idents = self.decomposition.actions if self.decomposition is not None else ()
        for i, step in enumerate(self.steps):
            node: dict[str, Any] = {"name": step.name, "args": list(step.args)}
            if idents:
                node["id"] = idents[i]
            if step.time is not None:
                node["time"] = _number(step.time)
            if step.duration is not None:
                node["duration"] = _number(step.duration)
            if step.start_date is not None:
                node["start_date"] = step.start_date
            if step.end_date is not None:
                node["end_date"] = step.end_date
            steps.append(node)
        document["steps"] = steps
        if self.decomposition is not None:
            document["decomposition"] = {
                "root": list(self.decomposition.root),
                "tasks": [
                    {
                        "id": item.ident,
                        "name": item.name,
                        "args": list(item.args),
                        "method": item.method,
                        "subtasks": list(item.subtasks),
                    }
                    for item in self.decomposition.tasks
                ],
            }
            if self.instants is not None:
                instants = self.instants
                document["decomposition"] |= {
                    "methods": {str(i): _number(t) for i, t in instants.methods.items()},
                    "ends": {str(i): _number(t) for i, t in instants.ends.items()},
                    "inlines": [
                        {
                            "id": inline.ident,
                            "parent": "root" if inline.parent is None else inline.parent,
                            "position": inline.position,
                            "time": _number(instants.inlines[inline.ident]),
                        }
                        for inline in self.decomposition.inlines
                    ],
                }
        return document

    def to_json(self, indent: int | None = 2) -> str:
        """El plan como texto JSON."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def simulate(task: GroundTask, indices: tuple[int, ...]) -> str | None:
    """Ejecuta el plan sobre la tarea y comprueba que alcanza el objetivo.

    Es una validación interna, más rápida que VAL pero sobre la tarea ya instanciada. En una
    tarea jerárquica, cada paso tiene que ser uno de los posibles en su red pendiente.

    Returns:
        ``None`` si el plan es válido, o una descripción del primer fallo.
    """
    state = task.init
    for step, index in enumerate(indices, start=1):
        action = task.action_at(index)
        if isinstance(task, HTNTask):
            applicable = any(a.index == index for a in task.applicable(state))
        else:
            applicable = action.applicable(state)
        if not applicable:
            return f"paso {step}: {action} no es aplicable"
        successor = task.apply(state, action)
        if successor is None:
            return f"paso {step}: {action} tiene un efecto numérico indefinido"
        state = successor
    if not task.is_goal(state):
        return "el plan no alcanza el objetivo"
    return None


def _number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def _clean(value: float) -> float:
    """Quita el ruido de coma flotante de los tiempos (sumas de ε), también el signo de un
    −0, que se escribiría ``-0.000``."""
    return round(value, 6) + 0.0


__all__ = ["Plan", "PlanStep", "simulate"]
