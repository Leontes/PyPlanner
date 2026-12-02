"""Heurísticas para la búsqueda jerárquica: una clásica sobre la composición relajada.

La heurística se calcula sobre :attr:`pyplanner.grounding.htn_task.HTNTask.composition` (la
``relaxation`` de la tarea), y cada estado se evalúa como el estado de la composición que le
corresponde: con los ``ok`` de las tareas que no están en su red pendiente (ver
:mod:`pyplanner.grounding.htn_task`).
"""

from collections.abc import Sequence

from pyplanner.grounding.htn_task import HTNTask
from pyplanner.grounding.task import State
from pyplanner.heuristics.base import Evaluation, Heuristic


class HTNHeuristic(Heuristic):
    """La heurística ``base`` (creada sobre la composición relajada) evaluada en el estado
    de la composición de cada estado de la búsqueda."""

    def __init__(self, task: HTNTask, base: Heuristic) -> None:
        super().__init__(task)
        self.base = base
        self.name = base.name
        self.device = base.device
        self.provides_preferred = base.provides_preferred
        self.composition = task.composition

    def evaluate_batch(self, states: Sequence[State]) -> list[Evaluation]:
        relaxed = self.composition.relaxed
        return self.base.evaluate_batch([relaxed(state) for state in states])

    def helpful(self, state: State, preferred: frozenset[int]) -> frozenset[int]:
        return self.base.helpful(self.composition.relaxed(state), preferred)
