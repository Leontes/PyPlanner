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
el formato temporal: ``2 0.000000: (cargar P1 T1) [5.000000]``.

**Los instantes de la descomposición.** En un plan con tiempo, detrás de ``<==`` va una sección de
comentarios (pandaPIparser y VAL los ignoran) con lo que el plan no dice de otra forma, para que
un comprobador externo pueda comprobar las condiciones de los métodos y de las inlines::

    ; instants
    ; method 1 0.000000
    ; end 1 7.000000
    ; inline 6 1 0 7.000000

``method <id> <t>``: el instante del método de la tarea compuesta ``<id>``; ``end <id> <t>``: su
fin; ``inline <id> <padre> <k> <t>``: la inline ``<id>``, la ``k``-ésima (desde 0, en el orden
escrito, con efectos o sin ellos) de la red del método de ``<padre>`` (o de la red objetivo,
``root``), en el instante ``<t>``. Las inlines tienen identificador, pero no van en las líneas de
la descomposición. El fin de una tarea compuesta es el primer instante que no es anterior al fin
de nada de lo de dentro ni a las cotas inferiores de su fin que dan sus restricciones de tiempo,
ni a lo que le piden otras tareas que lo consultan a través de un instante guardado. Las
secciones de un plan sin tiempo no llevan instantes.
"""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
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
class DecomposedInline:
    """Una inline del plan: su identificador, la tarea compuesta en cuya red está (``None``: la
    red objetivo) y su posición entre las inlines de esa red, en el orden escrito, desde 0."""

    ident: int
    parent: int | None
    position: int


@dataclass(frozen=True)
class Decomposition:
    """Cómo se descompone la red objetivo en el plan.

    Attributes:
        actions: el identificador de cada acción del plan, en el orden del plan.
        root: los de las tareas de la red objetivo.
        tasks: las tareas compuestas, en el orden en que se han descompuesto.
        inlines: las inlines aplicadas, en el orden del plan.
        method_steps: de cada tarea compuesta, el paso de la búsqueda (su posición entre los
            pasos) en que se aplica su método.
        inline_steps: de cada inline, el paso en que se aplica.
    """

    actions: tuple[int, ...]
    root: tuple[int, ...]
    tasks: tuple[DecomposedTask, ...]
    inlines: tuple[DecomposedInline, ...] = ()
    method_steps: Mapping[int, int] = field(default_factory=dict, compare=False)
    inline_steps: Mapping[int, int] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Instants:
    """Los instantes de la descomposición de un plan con tiempo (ver el módulo): el del método
    de cada tarea compuesta, su fin y el de cada inline, por identificador."""

    methods: Mapping[int, float]
    ends: Mapping[int, float]
    inlines: Mapping[int, float]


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
    #: La tarea compuesta en cuya red está cada tarea o inline (``None``: la red objetivo).
    parent: dict[int, int | None] = {}
    inlines: list[tuple[int, int, int]] = []  # identificador, posición y paso
    method_steps: dict[int, int] = {}
    for position, index in enumerate(indices):
        base, k = task.actions[index % size], index // size
        if task.outside_network(index):
            continue
        path, leaf = task.locate(network, base.index, k)
        instance = task.instances.get(base.index)
        if instance is None:
            if isinstance(leaf, GroundInlineLeaf):
                # Su pseudoacción se llama como su método más su posición en la red escrita.
                inlines.append((leaf.ident, int(base.name.rsplit(SEPARATOR, 1)[1]), position))
            elif task.is_step(base) and not isinstance(leaf, GroundRunningLeaf):
                actions.append(leaf.ident)  # una durativa, al empezar
            network = replace_at(network, path, task.remainder(leaf, base.index))
            continue
        assert isinstance(leaf, GroundTaskLeaf)
        sub = _tagged(instance.network, idents)
        subtasks = tuple(item.ident for item in leaves(sub) if isinstance(item, GroundTaskLeaf))
        if instance.written:  # en el orden escrito
            placed = sorted(zip(instance.written, subtasks, strict=True))
            subtasks = tuple(ident for _, ident in placed)
        owner = None if leaf.ident == root_leaf.ident else leaf.ident
        parent.update((item.ident, owner) for item in leaves(sub))
        name, args = leaf.key
        if leaf.ident == root_leaf.ident:
            root = subtasks  # la red objetivo (el método de la tarea raíz)
        elif SEPARATOR in name:
            # Una tarea auxiliar del grounding (ver pyplanner.grounding.htn): no sale, y sus
            # subtareas pasan a su padre.
            spliced[leaf.ident] = subtasks
        else:
            method_steps[leaf.ident] = position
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

    def visible(ident: int | None) -> int | None:
        """La tarea compuesta que sale en el plan: la de una tarea auxiliar es la de arriba."""
        while ident is not None and ident in spliced:
            ident = parent[ident]
        return ident

    tasks = [replace(item, subtasks=expand(item.subtasks)) for item in tasks]
    return Decomposition(
        tuple(actions),
        expand(root),
        tuple(tasks),
        tuple(DecomposedInline(i, visible(parent[i]), k) for i, k, _ in inlines),
        method_steps,
        {i: step for i, _, step in inlines},
    )


def instants_of(
    decomposition: Decomposition,
    times: Sequence[float],
    end_bounds: Mapping[int, float],
    action_ends: Mapping[int, float],
) -> Instants:
    """Los instantes de la descomposición (ver el módulo). ``times``: el instante de cada paso de
    la búsqueda; ``end_bounds``: de cada paso que aplica un método, la cota inferior del fin de
    su tarea que dan sus restricciones de tiempo; ``action_ends``: el fin de cada acción del plan,
    por identificador."""
    methods = {ident: times[step] for ident, step in decomposition.method_steps.items()}
    inline_times = {ident: times[step] for ident, step in decomposition.inline_steps.items()}
    inside: dict[int, list[int]] = {item.ident: list(item.subtasks) for item in decomposition.tasks}
    for inline in decomposition.inlines:
        if inline.parent is not None:
            inside[inline.parent].append(inline.ident)
    ends: dict[int, float] = {}

    def end(ident: int) -> float:
        if ident in action_ends:
            return action_ends[ident]
        if ident in inline_times:
            return inline_times[ident]
        if ident not in ends:
            low = end_bounds.get(decomposition.method_steps[ident], -math.inf)
            ends[ident] = max(methods[ident], low, *(end(child) for child in inside[ident]))
        return ends[ident]

    for item in decomposition.tasks:
        end(item.ident)
    return Instants(methods, ends, inline_times)


def instants_lines(decomposition: Decomposition, instants: Instants) -> Iterator[str]:
    """La sección de los instantes, en comentarios (ver el módulo), con seis decimales, como las
    acciones."""
    yield "; instants"
    for item in decomposition.tasks:
        yield f"; method {item.ident} {instants.methods[item.ident]:.6f}"
        yield f"; end {item.ident} {instants.ends[item.ident]:.6f}"
    for inline in decomposition.inlines:
        parent = "root" if inline.parent is None else inline.parent
        time = instants.inlines[inline.ident]
        yield f"; inline {inline.ident} {parent} {inline.position} {time:.6f}"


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


__all__ = [
    "DecomposedInline",
    "DecomposedTask",
    "Decomposition",
    "Instants",
    "decompose",
    "instants_lines",
    "instants_of",
    "ipc_lines",
]
