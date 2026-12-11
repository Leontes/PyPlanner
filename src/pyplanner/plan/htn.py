"""La descomposición de un plan jerárquico y su salida en el formato de las IPC.

La búsqueda (:mod:`pyplanner.grounding.htn_task`) devuelve los pasos: acciones primitivas,
métodos e inlines. La descomposición se reconstruye repitiéndolos sobre una red cuyas tareas
llevan un identificador (``ident``): cada método sustituye su tarea por la red del método, con
identificadores nuevos para sus tareas.

El formato es el de la competición jerárquica de las IPC (el que comprueba el verificador de
``pandaPIparser``)::

    ==>
    2 cargar P1 T1
    5 tornear P1
    4 descargar P1 T1
    root 1
    1 Fabricar P1 -> en-torno 2 3 4
    3 Mecanizar P1 -> rápido 5
    <==

Primero, las acciones del plan con su identificador; después, ``root`` con las tareas de la red
objetivo y una línea por tarea compuesta: ``id tarea args -> método subtareas``. Las inlines no
son tareas: no salen. Los nombres van con su grafía declarada.

En un plan con acciones durativas, cada acción lleva además su instante y su duración, como en
el formato temporal: ``2 0.000: (cargar P1 T1) [5.000]``.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import count

from pyplanner.grounding.htn import (
    SEPARATOR,
    GroundInlineLeaf,
    GroundNetwork,
    GroundRunningLeaf,
    GroundTaskLeaf,
    leaves,
)
from pyplanner.grounding.htn_task import HTNState, HTNTask, replace_at


@dataclass(frozen=True)
class DecomposedTask:
    """Una tarea compuesta del plan: su identificador, su nombre y argumentos, el método con
    el que se ha descompuesto y los identificadores de sus subtareas. Los nombres van con su
    grafía declarada."""

    ident: int
    name: str
    args: tuple[str, ...]
    method: str
    subtasks: tuple[int, ...]


@dataclass(frozen=True)
class Decomposition:
    """Cómo se descompone la red objetivo en el plan.

    Attributes:
        actions: el identificador de cada acción del plan, en el orden del plan.
        root: los de las tareas de la red objetivo.
        tasks: las tareas compuestas, en el orden en que se han descompuesto.
    """

    actions: tuple[int, ...]
    root: tuple[int, ...]
    tasks: tuple[DecomposedTask, ...]


def decompose(task: HTNTask, indices: Iterable[int]) -> Decomposition:
    """Reconstruye la descomposición de los pasos ``indices`` (los de la búsqueda).

    Raises:
        ValueError: si algún paso no tiene dónde ir en la red.
    """
    init = task.init
    assert isinstance(init, HTNState)
    idents = count()  # la tarea raíz, la 0, no sale en el plan
    network = _tagged(init.network, idents)
    (root_leaf,) = (leaf for leaf in leaves(network) if isinstance(leaf, GroundTaskLeaf))
    size = len(task.actions)
    actions: list[int] = []
    root: tuple[int, ...] = ()
    tasks: list[DecomposedTask] = []
    spliced: dict[int, tuple[int, ...]] = {}
    for index in indices:
        base, k = task.actions[index % size], index // size
        if task.is_timed_literal(index):
            continue
        path, leaf = task.locate(network, base.index, k)
        instance = task.instances.get(base.index)
        if instance is None:
            if task.is_step(base) and not isinstance(leaf, GroundRunningLeaf):
                actions.append(leaf.ident)  # una durativa, al empezar
            network = replace_at(network, path, task.remainder(leaf, base.index))
            continue
        assert isinstance(leaf, GroundTaskLeaf)
        sub = _tagged(instance.network, idents)
        subtasks = tuple(item.ident for item in leaves(sub) if isinstance(item, GroundTaskLeaf))
        name, args = leaf.key
        if leaf.ident == root_leaf.ident:
            root = subtasks  # la red objetivo (el método de la tarea raíz)
        elif SEPARATOR in name:
            # Una tarea auxiliar del grounding (ver pyplanner.grounding.htn): no sale, y sus
            # subtareas pasan a su padre.
            spliced[leaf.ident] = subtasks
        else:
            shown = task.shown
            tasks.append(
                DecomposedTask(
                    leaf.ident,
                    shown(name),
                    tuple(map(shown, args)),
                    shown(instance.name),
                    subtasks,
                )
            )
        network = replace_at(network, path, task.placed(leaf, sub, base.index))

    def expand(idents: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            child
            for ident in idents
            for child in (expand(spliced[ident]) if ident in spliced else (ident,))
        )

    tasks = [replace(item, subtasks=expand(item.subtasks)) for item in tasks]
    return Decomposition(tuple(actions), expand(root), tuple(tasks))


def ipc_lines(decomposition: Decomposition, steps: Iterable[str]) -> Iterator[str]:
    """Las líneas del plan en el formato de las IPC (sin los comentarios del final).

    ``steps`` son las acciones del plan ya escritas (``nombre arg1 arg2``, o en el formato
    temporal), en orden.
    """
    yield "==>"
    for ident, step in zip(decomposition.actions, steps, strict=True):
        yield f"{ident} {step}"
    yield " ".join(["root", *map(str, decomposition.root)])
    for item in decomposition.tasks:
        head = " ".join([str(item.ident), item.name, *item.args])
        yield " ".join([head, "->", item.method, *map(str, item.subtasks)])
    yield "<=="


def _tagged(network: GroundNetwork, idents: Iterator[int]) -> GroundNetwork:
    """La red con un identificador nuevo en cada tarea e inline."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        return replace(network, ident=next(idents))
    return replace(network, children=tuple(_tagged(child, idents) for child in network.children))


__all__ = ["DecomposedTask", "Decomposition", "decompose", "ipc_lines"]
