"""Grounding de las tareas HPDL: tareas compuestas, métodos y redes de tareas instanciados.

La búsqueda jerárquica (:mod:`pyplanner.grounding.htn_task`) avanza por la red de tareas
pendiente: aplica una tarea primitiva o una inline, o descompone una tarea compuesta con uno de sus
métodos. Este módulo instancia todo lo que hace falta para eso aprovechando el grounding de las
acciones (:mod:`pyplanner.grounding.grounder`):

* **Métodos como acciones.** Cada método es un esquema de pseudoacción con los parámetros de su
  tarea más sus variables, su precondición y ningún efecto, que el grounder conserva aunque no
  cambie el estado (como a las primitivas sin efectos, que también hacen falta para realizar su
  tarea). Lo mismo las inlines, con su condición y su efecto (y ``:!inline``, que según el
  manual nunca falla, como una pseudoacción sin precondición con el efecto condicionado a su
  condición).
* **La red objetivo** es la red de un método de una tarea raíz cuyas variables son las de la red
  objetivo: cada instancia es una forma de ligarlas.
* **Fórmulas de HPDL.** ``bind`` de un número define su variable: se sustituye por la expresión
  donde se usa. ``bind`` de un objeto es una igualdad. El corte y ``:sortby`` se instancian
  como su fórmula, y en la búsqueda se evalúan sobre el estado
  (:mod:`pyplanner.grounding.htn_control`); ``:print`` cuenta como cierto. Una variable con
  tipo en un literal (``TypeTest``) estrecha el tipo del parámetro. Un ``when`` cuya condición
  liga variables propias es un ``forall`` de ellas sobre el ``when``; si el orden de sus
  ligaduras importa, lo aplica la búsqueda (:meth:`_Builder.search_whens`).
* **Variables locales.** Una variable de un método que solo usa una de sus subtareas se elige
  en una tarea auxiliar que la envuelve (:meth:`_Builder.split_locals`), para que las
  elecciones independientes de las subtareas se sumen en vez de multiplicarse.
* **Poda.** Primero, por nombre: solo las tareas a las que se llega desde la red objetivo.
  Después, la composición relajada guiada por la demanda (:meth:`_Builder.composition`): una
  instancia de un método vale si alguien pide su tarea con esos argumentos, su precondición es
  alcanzable en la relajación y todas sus tareas se pueden realizar; así se ligan las variables
  que solo aparecen en las subtareas y las que solo reciben su valor desde arriba. Por último,
  de arriba abajo, solo queda lo que se alcanza desde la red objetivo. La tarea se instancia
  entonces con esas instancias y nada más.

Las redes instanciadas son árboles inmutables sin identificadores, para que dos estados de
búsqueda con la misma red pendiente sean iguales. En lo clásico, ``[ ]`` es una secuencia (SIADEX
la recorre en el orden escrito, sin volver atrás ni intercalar) y ``< >`` un bloque sin orden con
intercalado. Con acciones durativas, ``[ ]`` es un bloque que se solapa (:class:`GroundOverlap`).

**Acciones durativas.** Cada una se compila antes en dos acciones, su inicio y su fin (ver
:mod:`pyplanner.grounding.temporal`), que aquí son dos esquemas más. La tarea ``a`` de una red se
realiza con su fin, que exige su inicio; una instancia vale si lo son los dos.
"""

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cached_property
from random import Random
from typing import Any, cast

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.discrete import (
    DELTA,
    TIL_CLOCK,
    CompiledWorld,
    GroundWorld,
    _timed_literal_events,
    compile_world,
    ground_world,
    is_world_action,
)
from pyplanner.grounding.grounder import (
    GroundingContext,
    _has_continuous,
    ground_with_context,
    relaxed_instances,
)
from pyplanner.grounding.htn_control import (
    Control,
    Controlled,
    ControlledWhen,
    added_atoms,
    cut_predicates,
    has_control,
)
from pyplanner.grounding.htn_points import POINTS, START_POINT, points_on_clock, stored_points
from pyplanner.grounding.htn_python import derived_facts
from pyplanner.grounding.htn_windows import UNFOLD_LIMIT, TimedFacts, timed_facts
from pyplanner.grounding.numeric import NumExpr
from pyplanner.grounding.task import GroundAction, GroundTask
from pyplanner.grounding.temporal import (
    CompiledDomain,
    TemporalTask,
    compile_durative,
    durative_instances,
    temporal_task,
    timed_literal_actions,
)
from pyplanner.grounding.windows import Windows
from pyplanner.hpdl.python import PythonCode, require_permission
from pyplanner.loader.ast import (
    END,
    START,
    Action,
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
    Function,
    Imply,
    Inline,
    Maintain,
    Network,
    Not,
    Number,
    NumericEffect,
    Or,
    Parallel,
    Parameter,
    Permutation,
    Predicate,
    Print,
    Problem,
    Release,
    Sequence,
    SortBy,
    TaskCall,
    Term,
    TotalTime,
    TypeTest,
    Variable,
    VariableValue,
    When,
)
from pyplanner.loader.calendar import Calendar

#: Separador de los nombres de las pseudoacciones (``tarea@método``, ``tarea@método@k`` para
#: la inline k): ``@`` no puede aparecer en un nombre de HPDL, y los nombres no pueden empezar
#: por ``:`` porque el grounder reserva esos para los axiomas.
SEPARATOR = "@"
#: Nombre de la tarea raíz (la de la red objetivo).
ROOT = "@root"

TaskKey = tuple[str, tuple[str, ...]]


# --- Redes instanciadas ----------------------------------------------------------------------


#: La clave con la que se ordenan los elementos de un bloque sin orden (ver
#: :func:`permutation`): se compara sin construir textos.
OrderKey = tuple[Any, ...]

#: Un paso de la línea temporal y cuánto tiempo, por lo menos o como mucho, va después de él.
StepBound = tuple[int, float]


@dataclass(frozen=True)
class GroundTaskLeaf:
    """Una tarea de una red instanciada: compuesta o primitiva.

    ``ident`` identifica la tarea al reconstruir la descomposición de un plan
    (:mod:`pyplanner.plan.htn`); no cuenta para comparar redes.
    """

    key: TaskKey
    immediate: bool = False
    ident: int = field(default=-1, compare=False, repr=False)
    #: En una tarea temporal, los pasos que tienen que ir antes, con cuánto, y los que acaban
    #: justo antes (``over``: de ellos, los que van antes que el elemento anterior); ver
    #: :mod:`pyplanner.grounding.htn_temporal`. Tampoco cuentan para comparar redes.
    after: tuple[StepBound, ...] = field(default=(), compare=False, repr=False)
    since: tuple[StepBound, ...] = field(default=(), compare=False, repr=False)
    over: tuple[int, ...] = field(default=(), compare=False, repr=False)
    #: Sus restricciones de tiempo: su posición en :attr:`HTNGrounding.timings` (-1, ninguna).
    timing: int = -1

    @property
    def order(self) -> OrderKey:
        return (0, self.key, self.immediate, self.timing)


@dataclass(frozen=True)
class GroundRunningLeaf(GroundTaskLeaf):
    """Una acción durativa en curso: ha empezado y falta que acabe.

    ``limits``: lo que dicen de su fin las restricciones de su tarea, con los valores de cuando
    empezó: entre qué instantes acaba y entre qué duraciones dura."""

    limits: tuple[float, float, float, float] = (0.0, math.inf, 0.0, math.inf)
    #: Lo mismo, contado desde otros puntos: entre ``low`` y ``high`` después de cada uno.
    relative: tuple[tuple[int, float, float], ...] = field(default=(), compare=False, repr=False)
    #: El punto de su fin, si algo lo ha guardado antes de que llegue (-1, no).
    closing: int = field(default=-1, compare=False, repr=False)

    @property
    def order(self) -> OrderKey:
        return (4, self.key)


@dataclass(frozen=True)
class GroundInlineLeaf:
    """Una inline de una red instanciada: sus pseudoacciones (una por disyunto)."""

    actions: tuple[int, ...]
    immediate: bool = False
    ident: int = field(default=-1, compare=False, repr=False)
    #: Los valores que ha capturado su método de los ``bind`` de su precondición: por variable
    #: numérica auxiliar (su índice en la tarea), el valor al aplicar el método.
    captured: tuple[tuple[int, float], ...] = ()
    after: tuple[StepBound, ...] = field(default=(), compare=False, repr=False)
    since: tuple[StepBound, ...] = field(default=(), compare=False, repr=False)
    over: tuple[int, ...] = field(default=(), compare=False, repr=False)
    #: Los puntos del principio y del fin de la tarea que la contiene, si los guarda.
    scope: tuple[int, int] = field(default=(0, -1), compare=False, repr=False)

    @property
    def order(self) -> OrderKey:
        return (1, self.actions, self.immediate, self.captured)


@dataclass(frozen=True)
class GroundSequence:
    children: tuple["GroundNetwork", ...] = ()

    @cached_property
    def order(self) -> OrderKey:
        return (2, tuple(child.order for child in self.children))


@dataclass(frozen=True)
class GroundPermutation:
    children: tuple["GroundNetwork", ...] = ()

    @cached_property
    def order(self) -> OrderKey:
        return (3, tuple(child.order for child in self.children))


@dataclass(frozen=True)
class GroundOverlap:
    """Un bloque ``[ ]`` de una tarea con acciones durativas: sus elementos se pueden solapar,
    pero cada uno empieza cuando ha empezado todo lo de los anteriores (en el orden escrito,
    como los recorre SIADEX)."""

    children: tuple["GroundNetwork", ...] = ()

    @cached_property
    def order(self) -> OrderKey:
        return (5, tuple(child.order for child in self.children))


@dataclass(frozen=True)
class GroundSpan:
    """Una tarea compuesta con restricciones de tiempo, mientras dura lo que queda de ella (su
    único elemento): un intervalo que contiene a sus subtareas.

    Attributes:
        deadline: cuándo acaba, como tarde.
        length: cuánto dura, como mucho, desde el paso ``anchor`` (el de su método).
        stretched: si sus restricciones pueden alargarla más allá de sus subtareas.
        closing: el punto de su fin, si hace falta nombrarlo antes de que llegue (-1, no).
        release: con el tiempo discretizado, el instante antes del cual no acaba aunque ya no le
            quede nada dentro (lo que va detrás espera); ``-inf``, sin límite.
    """

    children: tuple["GroundNetwork", ...] = ()
    deadline: float = math.inf
    length: float = math.inf
    stretched: bool = False
    release: float = -math.inf
    anchor: int = field(default=0, compare=False, repr=False)
    closing: int = field(default=-1, compare=False, repr=False)

    @cached_property
    def order(self) -> OrderKey:
        return (6, tuple(child.order for child in self.children))


GroundBlock = GroundSequence | GroundPermutation | GroundOverlap | GroundSpan
GroundNetwork = GroundTaskLeaf | GroundInlineLeaf | GroundBlock

#: La red vacía.
EMPTY = GroundSequence()


def sequence(children: Iterable[GroundNetwork]) -> GroundNetwork:
    """Una secuencia normalizada: sin redes vacías, sin secuencias anidadas y, con un solo
    elemento, ese elemento."""
    flat: list[GroundNetwork] = []
    for child in children:
        if isinstance(child, GroundSequence):
            flat.extend(child.children)
        else:
            flat.append(child)
    return flat[0] if len(flat) == 1 else GroundSequence(tuple(flat))


def permutation(children: Iterable[GroundNetwork]) -> GroundNetwork:
    """Un bloque sin orden normalizado: sin redes vacías, sin bloques anidados, con sus elementos
    en un orden canónico (el bloque no depende de él) y, con un solo elemento, ese elemento."""
    flat: list[GroundNetwork] = []
    for child in children:
        if child == EMPTY:
            continue
        if isinstance(child, GroundPermutation):
            flat.extend(child.children)
        else:
            flat.append(child)
    if not flat:
        return EMPTY
    if len(flat) == 1:
        return flat[0]
    return GroundPermutation(tuple(sorted(flat, key=lambda child: child.order)))


def overlap(children: Iterable[GroundNetwork]) -> GroundNetwork:
    """Un bloque que se solapa normalizado: sin redes vacías, sin bloques anidados y, con un
    solo elemento, ese elemento."""
    flat: list[GroundNetwork] = []
    for child in children:
        if child == EMPTY:
            continue
        if isinstance(child, GroundOverlap):
            flat.extend(child.children)
        else:
            flat.append(child)
    if not flat:
        return EMPTY
    return flat[0] if len(flat) == 1 else GroundOverlap(tuple(flat))


def rebuilt(network: GroundBlock, children: Iterable[GroundNetwork]) -> GroundNetwork:
    """Una red normalizada de la misma clase que ``network`` con otros elementos."""
    if isinstance(network, GroundSpan):
        (child,) = children
        if child == EMPTY and network.release == -math.inf:
            return EMPTY
        return replace(network, children=(child,))  # con release, espera vacía a que llegue
    if isinstance(network, GroundPermutation):
        return permutation(children)
    if isinstance(network, GroundOverlap):
        return overlap(children)
    return sequence(children)


def leaves(network: GroundNetwork) -> Iterator[GroundTaskLeaf | GroundInlineLeaf]:
    """Las tareas e inlines de una red."""
    if isinstance(network, (GroundTaskLeaf, GroundInlineLeaf)):
        yield network
    else:
        for child in network.children:
            yield from leaves(child)


# --- El resultado del grounding ------------------------------------------------------------


@dataclass(frozen=True)
class MethodInstance:
    """Un método instanciado: de qué tarea, cuál, con qué ligadura y su red.

    ``written``: la posición en la red escrita de cada tarea de ``network``, en el orden de
    :func:`leaves`, si no es la misma (``< >`` ordena sus elementos de otra forma). El plan da las
    subtareas en el orden escrito (ver :mod:`pyplanner.plan.htn`)."""

    task: TaskKey
    name: str
    binding: tuple[tuple[str, str], ...]
    network: GroundNetwork
    written: tuple[int, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class GroundTimeConstraint:
    """Una restricción de tiempo instanciada (ver
    :class:`~pyplanner.loader.ast.TimeConstraint`)."""

    variable: str
    comparator: str
    value: NumExpr


@dataclass
class HTNGrounding:
    """Lo que necesita la búsqueda jerárquica.

    Attributes:
        task: la tarea instanciada. Sus acciones son las primitivas, los métodos (coste 0, sin
            efectos) y las inlines (coste 0); los métodos y las inlines no salen en el plan.
        primitive: las acciones de cada tarea primitiva (varias si su precondición es
            disyuntiva).
        methods: los métodos de cada tarea compuesta, por índice de acción, en el orden en que
            están escritos (barajado, con una semilla fija, en las tareas ``:random``).
        instances: cada método, por índice de su acción.
        inlines: los índices de las acciones de las inlines.
        writing: las de las inlines con un efecto escrito. Cambian algo, aunque la instanciación
            les quite los efectos que nadie lee: con separación, van seguidas de ella.
        root: la tarea raíz, cuyos métodos son las formas de ligar las variables de la red
            objetivo.
        spelling: la grafía declarada de los nombres que no están en minúsculas, para
            escribir los planes con ella.
        cut: las tareas con corte de métodos (``(! (:method …) …)``): de ellas solo se usa el
            primer método, en el orden de ``methods``, que tenga alguna instancia aplicable.
        control: el control de la búsqueda en las fórmulas (el corte y ``:sortby``), si lo
            hay (ver :mod:`pyplanner.grounding.htn_control`).
        ends: con acciones durativas, las acciones de fin de cada una (``primitive`` tiene las
            de inicio).
        temporal: con acciones durativas, restricciones de tiempo o hechos que cambian con él,
            la tarea temporal de las mismas acciones: su línea temporal, sus duraciones y sus
            invariantes.
        timings: las restricciones de tiempo de las tareas de las redes (ver
            :attr:`GroundTaskLeaf.timing`).
        windows: los hechos que van por sus intervalos (ver
            :mod:`pyplanner.grounding.htn_windows`).
        doubt: por qué una búsqueda agotada no demuestra que no haya plan (``None``: sí).
        points: las funciones que guardan puntos de tiempo (ver
            :mod:`pyplanner.grounding.htn_points`).
        calendar: el calendario del problema, para escribir las fechas del plan.
        world: con procesos o eventos, los procesos, los eventos y las acciones durativas (ver
            :mod:`pyplanner.grounding.htn_discrete`); ``None`` si no hay.
        til_times: con ``world``, los instantes de los literales temporizados.
        snaps: con ``world``, la acción durativa de cada esquema de inicio o de fin, y si es el
            de fin.
        delta: con ``world``, el paso de tiempo de las esperas.
        makespan_metric: con ``world``, si la métrica es ``(minimize (total-time))``.
        continuous: si las acciones durativas del dominio tienen efectos continuos (``#t``): es
            HPDL+, y el motor temporal deja entre los pasos que dependen uno de otro la separación
            de PDDL 2.1, como pide VAL, en lugar de la de SIADEX (0).
    """

    task: GroundTask
    primitive: dict[TaskKey, tuple[int, ...]]
    methods: dict[TaskKey, tuple[int, ...]]
    instances: dict[int, MethodInstance]
    inlines: frozenset[int]
    writing: frozenset[int] = frozenset()
    root: TaskKey = (ROOT, ())
    spelling: Mapping[str, str] = field(default_factory=dict)
    cut: frozenset[str] = frozenset()
    control: Control | None = None
    when_effects: Mapping[int, GroundAction] = field(default_factory=dict)
    ends: Mapping[TaskKey, tuple[int, ...]] = field(default_factory=dict)
    temporal: TemporalTask | None = None
    timings: tuple[tuple[GroundTimeConstraint, ...], ...] = ()
    windows: Mapping[Atom, Windows] = field(default_factory=dict)
    doubt: str | None = None
    points: frozenset[str] = frozenset()
    calendar: Calendar = field(default_factory=Calendar)
    world: GroundWorld | None = None
    til_times: tuple[float, ...] = ()
    snaps: Mapping[str, tuple[str, bool]] = field(default_factory=dict)
    delta: float = DELTA
    makespan_metric: bool = False
    continuous: bool = False

    def is_step(self, action: GroundAction) -> bool:
        """``True`` si la acción sale en el plan (una primitiva, no un método ni una inline)."""
        return action.index not in self.instances and action.index not in self.inlines


def ground_htn(
    domain: Domain, problem: Problem, python: bool = False, delta: float = DELTA
) -> HTNGrounding:
    """Instancia una tarea HPDL para la búsqueda jerárquica. ``python``: si se puede ejecutar
    su código Python (ver :mod:`pyplanner.hpdl.python`); ``delta``: el paso de tiempo de las
    esperas, si tiene procesos o eventos (ver :mod:`pyplanner.grounding.htn_discrete`).

    Raises:
        UnsupportedFeatureError: si usa algo que la búsqueda jerárquica todavía no admite.
        PythonNotAllowedError: si tiene código Python y no se puede ejecutar.
        PythonCodeError: si su código falla.
    """
    if problem.tasks_goal is None:
        raise UnsupportedFeatureError("el problema no tiene red objetivo")
    if delta <= 0:
        raise ValueError("el paso de tiempo δ tiene que ser positivo")
    require_permission(domain, problem, python)
    code = PythonCode.of(domain, problem)
    if code is not None:
        code.compile()  # :PyInit se ejecuta siempre, como en SIADEX
        domain, problem = derived_facts(domain, problem, code)
        problem = replace(problem, computed=code)
    try:
        return _Builder(domain, problem, delta).build()
    except UnsupportedFeatureError as temporal_error:
        if domain.processes or domain.events:
            raise
        if not any(_has_continuous(a.effect) for a in domain.durative_actions):
            raise
        # Lo que el motor temporal no puede expresar (ritmos que dependen de variables que
        # cambian de forma continua...), con el tiempo discretizado, como en lo clásico.
        try:
            grounding = _Builder(domain, problem, delta, world=True).build()
        except UnsupportedFeatureError:
            raise temporal_error from None
        note = (
            f"el motor temporal no admite esta tarea ({temporal_error}): se usa el motor con el "
            "tiempo discretizado"
        )
        task = grounding.task
        return replace(grounding, task=replace(task, notes=(*task.notes, note)))


# --- Fórmulas de HPDL a fórmulas del grounder ------------------------------------------------


@dataclass
class InSearch:
    """Lo que de una fórmula se evalúa en la búsqueda, con el control (ver
    :mod:`pyplanner.grounding.htn_control`), en lugar de al instanciar.

    Attributes:
        reading: las funciones y los derivados con código que leen el estado.
        changing: las funciones que cambia alguna acción o inline. Una función con código con
            un argumento que usa alguna de estas o de ``reading`` (lo que liga ``bind`` a una
            variable numérica) se calcula en la búsqueda; con argumentos fijos, al instanciar.
        found: si la fórmula tiene algo de eso (lo apunta :func:`lower_formula`).
        reads: los términos de las funciones que lee eso (salvo las de código que lee el
            estado): la búsqueda necesita sus valores, aunque ya no los lea ninguna condición.
    """

    reading: frozenset[str] = frozenset()
    changing: frozenset[str] = frozenset()
    found: bool = False
    reads: list[FluentTerm] = field(default_factory=list)


def lower_formula(
    formula: Formula,
    substitution: dict[str, Expression],
    tests: list[TypeTest],
    top: bool = True,
    search: InSearch | None = None,
) -> Formula:
    """La fórmula sin las construcciones de HPDL que el grounder no conoce.

    ``substitution`` acumula las variables numéricas que define ``bind`` (en el orden de una
    conjunción, como las evalúa SIADEX); ``tests``, las variables con tipo de la conjunción
    exterior, que estrechan el tipo de su parámetro. El corte y ``:sortby``, que controlan la
    búsqueda de SIADEX, cuentan aquí como su fórmula. Lo que se evalúa en la búsqueda
    (``search``: lo que usa código que lee el estado o argumentos que cambian) se puede cumplir
    (lo comprueba el control). Sin ``search``, eso lo rechaza el grounder.
    """
    reading = search.reading if search is not None else frozenset()

    def lower(
        formula: Formula,
        substitution: dict[str, Expression],
        tests: list[TypeTest],
        top: bool,
        positive: bool = True,
    ) -> Formula:
        if isinstance(formula, (Atom, Comparison)):
            lowered = formula
            if isinstance(formula, Comparison):
                lowered = Comparison(
                    formula.comparator,
                    _substitute(formula.left, substitution),
                    _substitute(formula.right, substitution),
                )
            if search is not None and (
                _reads(lowered, reading) or _varies(lowered, search.changing | reading)
            ):
                for call in _all_nodes(lowered):
                    if isinstance(call, CodeCall) and call.function in search.changing:
                        raise UnsupportedFeatureError(
                            f"todavía no se admite {call}, con un argumento que cambia en la "
                            f"búsqueda: alguna acción asigna '{call.function}'"
                        )
                search.found = True
                search.reads += _read_terms(lowered, reading)
                return And() if positive else Or()
            return lowered
        if isinstance(formula, (Cut, SortBy)):
            return lower(formula.arg, substitution, tests, top, positive)
        if isinstance(formula, Print):
            return And()
        if isinstance(formula, TypeTest):
            if not top or not isinstance(formula.term, Variable):
                raise UnsupportedFeatureError(
                    f"todavía no se admite una variable con tipo ({formula}) dentro de or, not, "
                    "imply o un cuantificador"
                )
            tests.append(formula)
            return And()
        if isinstance(formula, Bind):
            if isinstance(formula.value, (Variable, Constant)):
                return Equals(formula.variable, formula.value)
            substitution[formula.variable.name] = _substitute(formula.value, substitution)
            return And()
        if isinstance(formula, And):
            args = (cast(Formula, arg) for arg in formula.args)
            return And(tuple(lower(arg, substitution, tests, top, positive) for arg in args))
        if isinstance(formula, Or):
            return Or(
                tuple(
                    lower(arg, dict(substitution), tests, False, positive) for arg in formula.args
                )
            )
        if isinstance(formula, Not):
            return Not(lower(formula.arg, dict(substitution), tests, False, not positive))
        if isinstance(formula, Imply):
            scope = dict(substitution)
            return Imply(
                lower(formula.left, scope, tests, False, not positive),
                lower(formula.right, scope, tests, False, positive),
            )
        if isinstance(formula, Exists):
            # Las variables con tipo de la conjunción del exists estrechan sus variables (así
            # llegan las de la precondición de una acción, que el loader cuantifica).
            inner: list[TypeTest] = []
            body = lower(formula.arg, dict(substitution), inner, top, positive)
            names = {p.name for p in formula.parameters}
            own = [t for t in inner if isinstance(t.term, Variable) and t.term.name in names]
            tests.extend(t for t in inner if t not in own)
            return Exists(_narrowed(formula.parameters, own), body)
        if isinstance(formula, Forall):
            body = lower(formula.arg, dict(substitution), tests, False, positive)
            return Forall(formula.parameters, body)
        return formula

    return lower(formula, substitution, tests, top)


def _reads(node: object, reading: frozenset[str]) -> bool:
    """Si ``node`` usa alguna de las funciones o los derivados ``reading``."""
    if isinstance(node, Atom):
        return node.predicate in reading
    if isinstance(node, (FluentTerm, CodeCall)):
        return node.function in reading or any(_reads(arg, reading) for arg in node.args)
    if isinstance(node, Comparison):
        return _reads(node.left, reading) or _reads(node.right, reading)
    if isinstance(node, Arithmetic):
        return any(_reads(arg, reading) for arg in node.args)
    return False


def _read_terms(node: object, reading: frozenset[str]) -> Iterator[FluentTerm]:
    """Los términos de las funciones que lee ``node``, salvo las de ``reading``."""
    if isinstance(node, FluentTerm):
        if node.function not in reading:
            yield node
    elif isinstance(node, Comparison):
        yield from _read_terms(node.left, reading)
        yield from _read_terms(node.right, reading)
    elif isinstance(node, (Arithmetic, CodeCall)):
        for arg in node.args:
            yield from _read_terms(arg, reading)


def _varies(node: object, changing: frozenset[str]) -> bool:
    """Si ``node`` lleva una función con código con un argumento cuyo valor puede cambiar en la
    búsqueda: usa alguna de las funciones ``changing`` o una variable auxiliar de las que
    capturan los métodos, o no es un número ni una función."""
    if isinstance(node, Comparison):
        return _varies(node.left, changing) or _varies(node.right, changing)
    if isinstance(node, Arithmetic):
        return any(_varies(arg, changing) for arg in node.args)
    if isinstance(node, CodeCall):
        return any(
            _varies(arg, changing) or not _fixed(arg, changing)
            for arg in node.args
            if not isinstance(arg, (Variable, Constant))
        )
    return False


def _fixed(node: object, changing: frozenset[str]) -> bool:
    """Si la expresión ``node`` tiene un valor fijo en la búsqueda (ver :func:`_varies`)."""
    if isinstance(node, Number):
        return True
    if isinstance(node, (FluentTerm, CodeCall)):
        if node.function in changing or node.function.startswith(CAPTURED):
            return False
        return all(
            isinstance(arg, (Variable, Constant)) or _fixed(arg, changing) for arg in node.args
        )
    if isinstance(node, Arithmetic):
        return all(_fixed(arg, changing) for arg in node.args)
    return False


def _substitute(expression: Expression, substitution: Mapping[str, Expression]) -> Expression:
    if isinstance(expression, VariableValue):
        value = substitution.get(expression.variable.name)
        if value is None:
            raise UnsupportedFeatureError(
                f"todavía no se admite usar la variable numérica '{expression.variable}' antes "
                "de su bind ni fuera de la condición que la liga, su efecto y, si es la "
                "precondición de un método, sus inlines"
            )
        return value
    if isinstance(expression, Arithmetic):
        return Arithmetic(
            expression.op, tuple(_substitute(a, substitution) for a in expression.args)
        )
    if isinstance(expression, CodeCall):
        return CodeCall(
            expression.function,
            tuple(
                a if isinstance(a, (Variable, Constant)) else _substitute(a, substitution)
                for a in expression.args
            ),
        )
    return expression


@dataclass(frozen=True)
class _OwnWhen(ForallEffect):
    """Un ``when`` con variables propias, ya traducido para el grounder: un ``forall`` de esas
    variables sobre el ``when``. ``index`` es su posición entre los de su esquema
    (:attr:`_Builder.own`)."""

    index: int = -1


@dataclass(frozen=True)
class _Own:
    """Un ``when`` con variables propias de un esquema, para aplicarlo en la búsqueda.

    Attributes:
        condition: su condición tal como está escrita (con el corte y ``:sortby``), con las
            variables numéricas de fuera sustituidas por su expresión.
        effect: su efecto, ya traducido.
        written: su efecto tal como está escrito.
        variables: sus variables propias (las de objetos).
    """

    condition: Formula
    effect: Effect
    written: Effect
    variables: tuple[str, ...]


def lower_effect(
    effect: Effect,
    substitution: Mapping[str, Expression] | None = None,
    own: list[_Own] | None = None,
    nested: bool = False,
) -> Effect:
    """El efecto con las variables numéricas sustituidas por su expresión.

    ``substitution`` son las que liga la condición evaluada en el mismo estado (la precondición
    de la acción o la condición de la inline). ``:maintain`` y su liberación se dejan como
    están: las traduce :meth:`_Builder.protect`.

    Un ``when`` con variables propias se aplica una vez por cada ligadura de su condición: es
    un ``forall`` de ellas sobre el ``when`` (:class:`_OwnWhen`). ``own`` recoge, en el orden
    escrito, los que no están dentro de otro ``forall`` o ``when`` (``nested``), que la
    búsqueda puede aplicar con el control de la búsqueda (:meth:`_Builder.search_whens`).
    """
    scope = dict(substitution or {})
    if isinstance(effect, (Maintain, Release)):
        return effect
    if isinstance(effect, And):
        args = (lower_effect(cast(Effect, arg), scope, own, nested) for arg in effect.args)
        return And(tuple(args))
    if isinstance(effect, ForallEffect):
        return ForallEffect(effect.parameters, lower_effect(effect.arg, scope, own, True))
    if isinstance(effect, When):
        outer = dict(scope)
        names = {p.name for p in effect.variables}
        tests: list[TypeTest] = []
        condition = lower_formula(effect.condition, scope, tests, bool(names))
        for test in tests:
            if not (isinstance(test.term, Variable) and test.term.name in names):
                raise UnsupportedFeatureError(
                    f"todavía no se admite una variable con tipo ({test}) en la condición de "
                    "un when, salvo las que liga ella"
                )
        lowered = When(condition, lower_effect(effect.arg, scope, own, True))
        if not names:
            return lowered
        parameters = _narrowed(effect.variables, tests)
        if nested or own is None:
            if has_control(effect.condition):
                raise UnsupportedFeatureError(
                    "todavía no se admiten el corte ni :sortby en la condición de un when con "
                    "variables propias dentro de un forall o de otro when"
                )
            return ForallEffect(parameters, lowered)
        written = _map_values(effect.condition, outer) if outer else effect.condition
        variables = tuple(p.name for p in effect.variables)
        own.append(_Own(cast(Formula, written), lowered.arg, effect.arg, variables))
        return _OwnWhen(parameters, lowered, len(own) - 1)
    if isinstance(effect, NumericEffect):
        return replace(effect, value=_substitute(effect.value, scope))
    return effect


def _map_values(node: object, substitution: Mapping[str, Expression]) -> object:
    """``node`` con las variables numéricas de ``substitution`` sustituidas por su expresión
    (y lo demás, igual)."""
    if isinstance(node, VariableValue):
        return substitution.get(node.variable.name, node)
    if isinstance(node, tuple):
        mapped = tuple(_map_values(item, substitution) for item in node)
        return node if all(a is b for a, b in zip(mapped, node, strict=True)) else mapped
    if is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for item in fields(node):
            if not item.init:
                continue
            value = getattr(node, item.name)
            new = _map_values(value, substitution)
            if new is not value:
                changes[item.name] = new
        return replace(node, **changes) if changes else node
    return node


def _narrowed(parameters: tuple[Parameter, ...], tests: list[TypeTest]) -> tuple[Parameter, ...]:
    narrow = {test.term.name: test.types for test in tests if isinstance(test.term, Variable)}
    return tuple(Parameter(p.name, narrow.get(p.name, p.types)) for p in parameters)


# --- Construcción -------------------------------------------------------------------------------

#: Prefijos de los predicados auxiliares del grounding. Con ``@`` no chocan con los de HPDL.
DONE = "@done"
APPLIED = "@applied"
ALLOWED = "@allowed"
WANT = "@want"
PROTECTED = "@protected"
#: Las acciones auxiliares que hacen que el grounder no dé por fijos los hechos que van por sus
#: intervalos (``@window@p``); no salen en la tarea.
WINDOW = "@window"
#: Las acciones auxiliares con los ``when`` que se aplican en la búsqueda (``@when@esquema``).
WHEN = "@when"
#: Las variables numéricas auxiliares con lo que liga ``bind`` en la precondición de un método
#: para sus inlines (``@captured@tarea@método@v``).
CAPTURED = "@captured"
#: Marca del adornamiento en los nombres de los esquemas y de los hechos de demanda
#: (``tarea@^0.2``: los argumentos 0 y 2 llegan ligados).
ADORNED = "^"

#: Un adornamiento: las posiciones de los argumentos de una tarea que llegan ligados.
Adornment = frozenset[int]


def _aux(prefix: str, name: str) -> str:
    return f"{prefix}{SEPARATOR}{name}"


def _adorned(name: str, bound: Adornment) -> str:
    return f"{name}{SEPARATOR}{ADORNED}{'.'.join(map(str, sorted(bound)))}"


def _want(task: str, bound: Adornment) -> str:
    return _aux(WANT, _adorned(task, bound))


@dataclass(frozen=True)
class _Demand:
    """Lo que una subtarea de un método recibe ligado, con un adornamiento de su tarea: las
    posiciones de sus argumentos (``bound``) y los átomos de la precondición que las ligan
    (``atoms``, los conectados con la subtarea)."""

    index: int
    call: TaskCall
    atoms: tuple[Formula, ...]
    bound: Adornment


@dataclass(frozen=True)
class _Schema:
    """Un esquema de la tarea instanciada: una primitiva, un método (o la red objetivo) o una
    inline, con su precondición y su efecto ya traducidos."""

    name: str
    kind: str  # "action", "method" o "inline"
    parameters: tuple[Parameter, ...]
    precondition: Formula
    effect: Effect = And()
    #: De un método: su tarea, su nombre, su red, cuántos parámetros son de la tarea y sus
    #: inlines (nombre y si nunca falla, como :!inline).
    task: str = ""
    method: str = ""
    network: Network | None = None
    task_arity: int = 0
    inlines: tuple[tuple[str, bool], ...] = ()
    #: De una inline: su método.
    owner: str = ""
    #: Lo que lee además lo que se evalúa en la búsqueda (ver :class:`InSearch`).
    reads: tuple[FluentTerm, ...] = ()

    @property
    def variables(self) -> tuple[Variable, ...]:
        return tuple(p.variable for p in self.parameters)


@dataclass
class _Selection:
    """Las acciones de una tarea instanciada que sirven: las primitivas, los métodos y las
    inlines realizables de abajo arriba que se alcanzan desde la red objetivo."""

    primitive: dict[TaskKey, tuple[int, ...]]
    instances: dict[int, MethodInstance]
    inlines: set[int]
    #: Las tareas que se alcanzan desde la red objetivo.
    tasks: set[TaskKey] = field(default_factory=set)
    #: Las acciones de fin de las acciones durativas (las de inicio, en ``primitive``).
    ends: dict[TaskKey, tuple[int, ...]] = field(default_factory=dict)

    def actions(self) -> list[int]:
        primitive = {
            i
            for group in (self.primitive, self.ends)
            for indices in group.values()
            for i in indices
        }
        return sorted(primitive | set(self.instances) | self.inlines)


class _Builder:
    """Instancia la tarea en dos pasadas del grounder (después de separar las variables
    locales de los métodos y de quedarse con lo que se alcanza por nombre).

    1. **Composición relajada, guiada por la demanda.** Cada primitiva añade ``@done@a(args)``;
       cada método exige los ``@done`` de sus subtareas y, si sus inlines se cumplen, añade el
       de su tarea. Un método con inlines empieza antes (``@applied``, que exigen sus inlines)
       con su precondición, para que lo que añaden sus inlines sirva a sus tareas. Cada tarea,
       además, solo se instancia con los argumentos con que alguien la pide (``@want``). Así
       la alcanzabilidad relajada liga las variables que solo aparecen en las subtareas o que
       solo reciben su valor desde arriba, sin probar todos los objetos de su tipo, y descarta
       lo que no se puede realizar. Después se poda de arriba abajo desde la red objetivo.
    2. **La tarea.** Los esquemas originales, cada uno con la condición de ser una de las
       instancias que han quedado (``@allowed@esquema``, un hecho estático que el grounder
       quita de la precondición). Los ``when`` que aplica la búsqueda van aparte, en una
       acción auxiliar con los mismos parámetros y precondición (``@when@esquema``), que no es
       un paso: da sus efectos a la alcanzabilidad y a la composición relajada.
    """

    def __init__(
        self, domain: Domain, problem: Problem, delta: float = DELTA, world: bool = False
    ) -> None:
        self.domain = domain
        self.problem = problem
        self.delta = delta
        #: Si el dominio, entero (luego se reduce a lo alcanzable), tiene efectos continuos.
        self.continuous = any(_has_continuous(a.effect) for a in domain.durative_actions)
        #: Si se usa el tiempo discretizado aunque no haya procesos ni eventos (ver ground_htn).
        self.force_world = world
        #: Con procesos o eventos, el mundo del motor discretizado (ver compile_world) y sus
        #: acciones: los procesos (los de las acciones durativas también) y los eventos, que no
        #: son pasos, pero cuentan en las dos pasadas del grounder.
        self.world: CompiledWorld | None = None
        self.world_actions: list[Action] = []
        #: Con ``world``, los instantes de los literales temporizados (eventos de un reloj).
        self.til_times: tuple[float, ...] = ()
        #: Las funciones y los derivados con código que leen el estado: los evalúa el control.
        code = problem.computed
        self.reading = code.impure if isinstance(code, PythonCode) else frozenset()
        self.schemas: dict[str, _Schema] = {}
        self.task_parameters: dict[str, tuple[Parameter, ...]] = {ROOT: ()}
        #: Las acciones durativas compiladas en inicio y fin (``None`` si no hay), y la acción
        #: durativa de cada esquema de inicio o de fin, con si es el de fin.
        self.compiled: CompiledDomain | None = None
        self.snaps: dict[str, tuple[str, bool]] = {}
        #: Las restricciones de tiempo instanciadas, sin repetir.
        self.timings: dict[tuple[GroundTimeConstraint, ...], int] = {}
        #: Las tareas de las redes ya instanciadas: muchos métodos tienen las mismas.
        self.leaves: dict[tuple[TaskKey, bool, int], GroundTaskLeaf] = {}
        #: Los hechos que cambian con el tiempo, y las acciones de los literales temporizados, con
        #: sus instantes.
        self.facts = TimedFacts(domain, problem)
        #: Las funciones que guardan puntos de tiempo (ver :mod:`pyplanner.grounding.htn_points`).
        self.points: frozenset[str] = frozenset()
        self.literals: list[Action] = []
        self.literal_times: list[float] = []
        #: La posición de cada método en su tarea (los métodos se prueban en ese orden).
        self.order: dict[tuple[str, str], int] = {}
        #: Los when con variables propias de cada acción e inline (ver lower_effect), y la
        #: condición de las :!inline, que los guarda.
        self.own: dict[str, list[_Own]] = {}
        self.guards: dict[str, Formula] = {}
        #: Los que se aplican en la búsqueda (ver search_whens), por esquema: sus posiciones en
        #: own y lo que necesita el control de la búsqueda.
        self.split: dict[str, frozenset[int]] = {}
        self.whens: dict[str, tuple[ControlledWhen, ...]] = {}
        #: Los predicados cuyos hechos llevan su orden en el estado (ver Control).
        self.ordered: frozenset[str] = frozenset()
        #: Las fórmulas con control de la búsqueda que se evalúan en la búsqueda (ver
        #: :mod:`pyplanner.grounding.htn_control`), por esquema.
        self.controlled: dict[str, Controlled] = {}
        #: Los parámetros y los átomos que añade, en el orden escrito, cada acción e inline.
        self.added: dict[str, tuple[tuple[str, ...], tuple[Atom, ...]]] = {}
        #: Las inlines con un efecto escrito (no vacío), por nombre de esquema.
        self.writing: set[str] = set()
        #: Las variables numéricas auxiliares de los bind que capturan los métodos.
        self.captured_functions: list[Function] = []
        #: Las tareas con corte de métodos y las de métodos en orden aleatorio.
        self.cut: set[str] = set()
        self.random: set[str] = set()
        #: Las reglas de la composición que solo exigen la precondición de un método de una
        #: tarea con corte, y su método.
        self.precondition_rules: dict[str, str] = {}

    def compile_world(self) -> None:
        """Con procesos o eventos: el tiempo discretizado (ver
        :mod:`pyplanner.grounding.htn_discrete`). Las acciones durativas se compilan como en
        :func:`pyplanner.grounding.discrete.compile_world`: su inicio y su fin pasan a ser
        esquemas como los demás, y sus relojes, procesos."""
        if self.points:  # un instante guardado es el valor del reloj
            self.domain = points_on_clock(self.domain, TIL_CLOCK)
        # Las ventanas, desplegadas en literales temporizados (todas, o «todavía no»).
        self.facts = timed_facts(self.domain, self.problem, False)
        if self.facts.windows:
            raise UnsupportedFeatureError(
                "todavía no se admiten, con procesos o eventos, ventanas que se repiten tanto que "
                f"no se despliegan (más de {UNFOLD_LIMIT} literales temporizados)"
            )
        self.domain, self.problem = self.facts.domain, self.facts.problem
        world = compile_world(self.domain)
        snaps = []
        for schema in world.schemas:
            base, _, kind = schema.name.rpartition(SEPARATOR)
            if kind in (START, END):
                self.snaps[schema.name] = (base, kind == END)
                snaps.append(schema)
            else:
                self.world_actions.append(schema)
        for item in world.durative.values():
            self.task_parameters[item.action.name] = item.action.parameters
        self.world_actions += [*world.events, *world.processes]
        self.world = world
        extra_predicates: list[Predicate] = []
        extra_functions: list[Function] = []
        times = tuple(sorted({literal.time for literal in self.problem.timed_literals}))
        networks = [m.network for task in self.domain.tasks for m in task.methods]
        assert self.problem.tasks_goal is not None
        constrained = any(
            call.constraints for n in (*networks, self.problem.tasks_goal) for call in _calls(n)
        )
        if times or constrained or self.points:
            # Los literales temporizados, como eventos de un reloj global (como en el motor de
            # PDDL+): se aplican en su instante exacto. Las restricciones de tiempo lo leen.
            actions, extra_predicates, clock = _timed_literal_events(self.problem, times)
            self.world_actions += actions
            extra_functions.append(clock)
            values = (*self.problem.values, (FluentTerm(clock.name, ()), 0.0))
            self.problem = replace(self.problem, values=values, timed_literals=())
            self.til_times = times
        self.domain = replace(
            self.domain,
            actions=(*self.domain.actions, *snaps),
            predicates=(*self.domain.predicates, *world.predicates, *extra_predicates),
            functions=(*self.domain.functions, *world.functions, *extra_functions),
            durative_actions=(),
            processes=(),
            events=(),
        )

    def compile_time(self) -> None:
        """Compila las acciones durativas: sus acciones de inicio y fin pasan a ser esquemas
        como los demás (ver :func:`pyplanner.grounding.temporal.compile_durative`)."""
        compiled = compile_durative(self.domain)
        self.facts = timed_facts(self.domain, self.problem, bool(compiled.extra_targeted))
        self.problem = self.facts.problem
        if self.facts.domain is not self.domain:
            self.domain = self.facts.domain
            compiled = compile_durative(self.domain)
        if self.points:  # ?start y ?end cambian en cada paso
            compiled = replace(compiled, extra_targeted=compiled.extra_targeted | POINTS)
        self.literals, predicates, self.literal_times = timed_literal_actions(self.problem)

        def lowered(formula: Formula) -> Formula:
            return lower_formula(formula, {}, [])

        actions = []
        for item in compiled.actions:
            name = item.action.name
            self.snaps[item.start.name] = (name, False)
            self.snaps[item.end.name] = (name, True)
            self.task_parameters[name] = item.action.parameters
            watches = tuple(
                replace(
                    watch,
                    start=None if watch.start is None else lowered(watch.start),
                    over_all=lowered(watch.over_all),
                )
                for watch in item.watches
            )
            invariant = None if item.invariant is None else lowered(item.invariant)
            actions.append(replace(item, invariant=invariant, watches=watches))
        self.compiled = replace(compiled, actions=tuple(actions))
        self.domain = replace(
            compiled.domain, predicates=(*compiled.domain.predicates, *predicates)
        )

    def timed(self) -> bool:
        """``True`` si hace falta el tiempo: hay acciones durativas, restricciones de tiempo,
        hechos que cambian con él o instantes guardados."""
        assert self.problem.tasks_goal is not None
        if self.problem.windows or self.problem.timed_literals or self.points:
            return True
        networks = [m.network for task in self.domain.tasks for m in task.methods]
        return bool(self.domain.durative_actions) or any(
            call.constraints
            for network in (*networks, self.problem.tasks_goal)
            for call in _calls(network)
        )

    def build(self) -> HTNGrounding:
        self.domain, self.problem, self.points = stored_points(self.domain, self.problem)
        if self.domain.processes or self.domain.events or self.force_world:
            self.compile_world()
        elif self.timed():
            self.compile_time()
        for action in self.domain.actions:
            tests: list[TypeTest] = []
            substitution: dict[str, Expression] = {}
            reading = frozenset() if action.name in self.snaps else self.reading
            search = None if action.name in self.snaps else self.in_search()
            precondition = lower_formula(action.precondition, substitution, tests, True, search)
            own: list[_Own] = []
            effect = lower_effect(action.effect, substitution, own)
            if own:
                self.own[action.name] = own
            parameters = _narrowed(action.parameters, tests)
            names = tuple(p.name for p in action.parameters)
            if has_control(action.precondition, reading) or (search is not None and search.found):
                self.controlled[action.name] = Controlled(action.precondition, names, names)
            self.added[action.name] = (names, added_atoms(action.effect))
            self.schemas[action.name] = _Schema(
                action.name,
                "action",
                parameters,
                precondition,
                effect,
                reads=tuple(search.reads) if search is not None else (),
            )
        for task in self.domain.tasks:
            self.task_parameters[task.name] = task.parameters
            if task.cut:
                self.cut.add(task.name)
            if task.random:
                self.random.add(task.name)
            for position, method in enumerate(task.methods):
                tests = []
                numbers: dict[str, Expression] = {}
                search = self.in_search()
                precondition = lower_formula(method.precondition, numbers, tests, True, search)
                parameters = _narrowed((*task.parameters, *method.variables), tests)
                self.order[(task.name, method.name)] = position
                if has_control(method.precondition, self.reading) or search.found:
                    self.controlled[f"{task.name}{SEPARATOR}{method.name}"] = Controlled(
                        method.precondition,
                        tuple(p.name for p in parameters),
                        tuple(p.name for p in task.parameters),
                        task=task.name,
                    )
                self.add_method(
                    task.name,
                    method.name,
                    len(task.parameters),
                    parameters,
                    precondition,
                    method.network,
                    method.precondition,
                    numbers,
                    tuple(search.reads),
                )
        assert self.problem.tasks_goal is not None
        self.order[(ROOT, "goal")] = 0
        self.add_method(
            ROOT, "goal", 0, self.problem.goal_variables, And(), self.problem.tasks_goal
        )
        if self.captured_functions:
            functions = (*self.domain.functions, *self.captured_functions)
            self.domain = replace(self.domain, functions=functions)
        self.protect()
        self.split_locals()
        self.keep_relevant()
        self.search_whens()
        origin: dict[str, str | None] = {}
        allowed = self.composed(origin)
        final, context = self.ground(*self.restricted(allowed))
        by_key = _by_key(final)
        auxiliary = {
            key: by_key.pop(key) for key in list(by_key) if key[0].startswith((WHEN, WINDOW))
        }
        timed = {action.name for action in self.literals}
        literals = [i for key in list(by_key) if key[0] in timed for i in by_key.pop(key)]
        if self.compiled is not None:
            # Sin las acciones durativas cuya duración no está definida.
            _, defined, _ = durative_instances(final, context, self.compiled)
            by_key = {
                key: indices
                for key, indices in by_key.items()
                if key[0] not in self.snaps or (self.snaps[key[0]][0], key[1]) in defined
            }
        world = None
        if self.world is not None:
            # Los procesos y los eventos no son pasos; las acciones durativas que no pueden
            # empezar o terminar (o sin reloj) no se pueden hacer.
            for key in [key for key in by_key if is_world_action(key[0])]:
                del by_key[key]
            world = ground_world(final, context, self.world.durative)
            by_key = {
                key: indices
                for key, indices in by_key.items()
                if key[0] not in self.snaps or (self.snaps[key[0]][0], key[1]) in world.instance_of
            }
        selection = self.select(by_key, context)
        return self.assemble(final, context, selection, auxiliary, literals, world)

    def composed(self, origin: dict[str, str | None]) -> set[TaskKey]:
        """Las instancias que quedan de la composición relajada (en una función aparte para
        que lo que ocupa, millones de claves en las tareas grandes, se libere antes de la
        pasada de la tarea)."""
        # Las funciones que cambian con el tiempo (?duration, los efectos continuos) también
        # cuentan como variables: sin valor inicial, no son indefinidas.
        timed = self.compiled.extra_targeted if self.compiled is not None else frozenset()
        if self.world is not None and self.points:  # el ?start de las inlines, de la búsqueda
            timed |= {START_POINT}
        reached = relaxed_instances(*self.composition(origin), timed)
        keys = sorted({(o, args) for name, args in reached if (o := origin[name]) is not None})
        # Con corte de métodos, un método cuya precondición se cumple descarta los siguientes
        # aunque su red no se pueda realizar: esas instancias también se quedan.
        blocking = {
            (self.precondition_rules[name], args)
            for name, args in reached
            if name in self.precondition_rules
        }
        del reached
        composed = self.select({key: [i] for i, key in enumerate(keys)})
        allowed = {keys[i] for i in composed.actions()}
        for name, args in blocking:
            schema = self.schemas[name]
            if (schema.task, args[: schema.task_arity]) in composed.tasks:
                allowed.add((name, args))
        return allowed

    def add_method(
        self,
        task: str,
        method: str,
        task_arity: int,
        parameters: tuple[Parameter, ...],
        precondition: Formula,
        network: Network,
        written: Formula | None = None,
        numbers: Mapping[str, Expression] | None = None,
        reads: tuple[FluentTerm, ...] = (),
    ) -> None:
        """Añade el esquema de un método y los de sus inlines. ``written`` es la precondición
        tal como está escrita (``precondition``, ya traducida para el grounder); ``numbers``,
        lo que liga en ella ``bind`` a un número, y ``reads``, lo que lee además lo que de ella
        se evalúa en la búsqueda.

        El valor de un ``bind`` de la precondición que usa una inline es el de cuando se
        aplica el método: el método lo asigna a una variable auxiliar (``@captured@…``), que
        es la que usa la inline, y la búsqueda lo lleva en la red pendiente
        (:attr:`GroundInlineLeaf.captured`). Si el valor no está definido, el método no se
        puede aplicar."""
        name = f"{task}{SEPARATOR}{method}"
        names = tuple(p.name for p in parameters)
        network = self.timed_by_numbers(network, numbers or {})
        used = {
            item.variable.name
            for inline in _inlines(network)
            for item in _all_nodes((inline.condition, inline.effect))
            if isinstance(item, VariableValue)
        }
        captured = {
            variable: FluentTerm(_aux(CAPTURED, f"{name}{SEPARATOR}{variable.lstrip('?')}"))
            for variable in (numbers or {})
            if variable in used
        }
        self.captured_functions += [Function(term.function) for term in captured.values()]
        # Lo que está ligado antes de cada inline: la tarea, la precondición y lo anterior de
        # la red, en el orden escrito.
        known = {*names[:task_arity], *(v.name for v in _all_variables(written or And()))}
        before: list[frozenset[str]] = []
        for leaf in _leaves_in_order(network):
            if isinstance(leaf, Inline):
                before.append(frozenset(known))
            known.update(v.name for v in _all_variables(leaf))
        inlines = []
        for k, inline in enumerate(_inlines(network)):
            inline_name = f"{name}{SEPARATOR}{k}"
            tests: list[TypeTest] = []
            substitution: dict[str, Expression] = dict(captured)
            top = not inline.cut  # una variable con tipo estrecha la inline si puede fallar
            if inline.cut and any(_reads(n, self.reading) for n in _all_nodes(inline.condition)):
                raise UnsupportedFeatureError(
                    "todavía no se admite el código que lee el estado (siadex.get_lunifiers) en "
                    "la condición de una :!inline"
                )
            search = self.in_search()
            condition = lower_formula(inline.condition, substitution, tests, top, search)
            if inline.cut and search.found:
                raise UnsupportedFeatureError(
                    "todavía no se admite en la condición de una :!inline una función con código "
                    "con un argumento que cambia en la búsqueda (lo que liga bind)"
                )
            own: list[_Own] = []
            effect = lower_effect(inline.effect, substitution, own)
            if own:
                self.own[inline_name] = own
                if inline.cut:
                    self.guards[inline_name] = cast(
                        Formula, _map_values(inline.condition, captured)
                    )
            if has_control(inline.condition, self.reading) or search.found:
                bound = tuple(n for n in names if n in before[k])
                self.controlled[inline_name] = Controlled(
                    inline.condition,
                    names,
                    bound,
                    inline.cut,
                    captured=tuple((v, term.function) for v, term in captured.items()),
                )
            self.added[inline_name] = (names, added_atoms(inline.effect))
            if _writes(inline.effect):
                self.writing.add(inline_name)
            reads_in = tuple(search.reads)
            if inline.cut:  # :!inline nunca falla: sin precondición, con el efecto condicionado
                schema = _Schema(
                    inline_name,
                    "inline",
                    parameters,
                    And(),
                    When(condition, effect),
                    owner=name,
                    reads=reads_in,
                )
            else:
                narrowed = _narrowed(parameters, tests)
                schema = _Schema(
                    inline_name, "inline", narrowed, condition, effect, owner=name, reads=reads_in
                )
            self.schemas[inline_name] = schema
            inlines.append((inline_name, inline.cut))
        assigned = tuple(
            NumericEffect("assign", term, (numbers or {})[variable])
            for variable, term in captured.items()
        )
        self.schemas[name] = _Schema(
            name,
            "method",
            parameters,
            precondition,
            And(assigned),
            task,
            method,
            network,
            task_arity,
            tuple(inlines),
            reads=reads,
        )

    def timed_by_numbers(self, network: Network, numbers: Mapping[str, Expression]) -> Network:
        """La red con las variables que liga ``bind`` a un número en la precondición del método
        sustituidas en sus restricciones de tiempo. Como la restricción se evalúa al empezar su
        tarea, todavía no se admite si su valor puede haber cambiado desde el método."""
        used = {
            node.variable.name
            for call in _calls(network)
            for node in _all_nodes(call.constraints)
            if isinstance(node, VariableValue)
        }
        if not used:
            return network
        for variable in sorted(used):
            value = numbers.get(variable)
            if value is None or self.changing & {
                node.function for node in _all_nodes(value) if isinstance(node, FluentTerm)
            }:
                raise UnsupportedFeatureError(
                    f"todavía no se admite usar '{variable}' en una restricción de tiempo: solo "
                    "vale una variable que liga la precondición del método a un valor que "
                    "ninguna acción cambia"
                )
        calls = {
            k: replace(call, constraints=cast(Any, _map_values(call.constraints, numbers)))
            for k, call in enumerate(_calls(network))
        }
        return _replace_calls(network, calls, iter(range(len(calls))))

    @cached_property
    def changing(self) -> frozenset[str]:
        """Las funciones que cambia alguna acción o inline."""
        assert self.problem.tasks_goal is not None
        networks = [m.network for task in self.domain.tasks for m in task.methods]
        effects = (
            *(action.effect for action in self.domain.actions),
            *(i.effect for n in (*networks, self.problem.tasks_goal) for i in _inlines(n)),
            *(action.effect for action in self.world_actions),
        )
        changing = {n.fluent.function for n in _all_nodes(effects) if isinstance(n, NumericEffect)}
        if self.compiled is not None:
            changing |= self.compiled.extra_targeted  # y los efectos continuos
        return frozenset(changing)

    @property
    def with_time(self) -> bool:
        """``True`` si las acciones tienen duración: con el motor temporal (``compile_time``) o
        con el tiempo discretizado (``compile_world``). ``[ ]`` es entonces un bloque que se
        solapa."""
        return self.compiled is not None or self.world is not None

    def in_search(self) -> InSearch:
        """Lo que se evalúa en la búsqueda de una precondición o una condición (ver
        :class:`InSearch`)."""
        return InSearch(self.reading, self.changing)

    def protect(self) -> None:
        """Traduce ``:maintain`` (según el manual: hace cierto el literal y lo protege) con un
        hecho auxiliar por literal protegido (``@protected@p``).

        ``(:maintain (p x))`` añade ``(p x)`` y ``(@protected@p x)``, y ``(not (:maintain
        (p x)))`` borra ``(@protected@p x)``. Una acción o una inline que borraría un literal
        protegido no es aplicable: su precondición exige que no lo esté (con un borrado
        condicional, que no lo esté si se cumple su condición). Si la misma acción quita la
        protección del literal que borra, puede borrarlo.
        """
        protected = {
            item.atom.predicate
            for schema in self.schemas.values()
            if schema.kind in ("action", "inline")
            for item in _maintained(schema.effect)
        }
        if not protected:
            return
        types = {p.name: p.parameters for p in self.domain.predicates}
        extra = tuple(Predicate(_aux(PROTECTED, name), types[name]) for name in sorted(protected))
        self.domain = replace(self.domain, predicates=(*self.domain.predicates, *extra))
        for name, schema in list(self.schemas.items()):
            if schema.kind not in ("action", "inline"):
                continue
            released = {
                (item.atom.predicate, item.atom.args)
                for item in _maintained(schema.effect)
                if isinstance(item, Release)
            }
            guards = tuple(_guards(schema.effect, frozenset(protected), released))
            effect = _unprotected(schema.effect)
            if guards or effect is not schema.effect:
                precondition = (
                    And((schema.precondition, *guards)) if guards else schema.precondition
                )
                self.schemas[name] = replace(schema, precondition=precondition, effect=effect)

    def split_locals(self) -> None:
        """Separa las variables locales de cada método: las que solo usa una de sus subtareas.

        Una variable de un método es local de una subtarea si solo aparece en ella (no en la
        tarea, en otra subtarea ni en una inline) y todo lo que la precondición dice de ella son
        literales que valen lo mismo cuando empieza la subtarea que cuando se aplica el método:
        los estáticos (los que ninguna acción ni inline cambia, como los tipos) y, si ninguna
        red tiene bloques sin orden (``< >``, donde se intercalarían otras tareas), también los
        que no cambia nada de lo que va antes de la subtarea en la red del método. Su valor
        puede elegirse entonces más tarde: se elige en una tarea auxiliar
        (``tarea@método@aux<k>``) que envuelve la subtarea, con un solo método (``pick``) que
        lleva esos literales. Así las elecciones independientes de las subtareas se suman en vez
        de multiplicarse: un método que elige el pan y el relleno de un bocadillo para cada niño
        ya no se instancia con todas las combinaciones de niño, pan y relleno. Las tareas
        auxiliares no salen en la descomposición del plan.
        """
        # Lo que va por sus intervalos no está en el estado, pero depende de cuándo se mira.
        static = self.static_predicates() - self.facts.by_windows
        methods = [s for s in self.schemas.values() if s.kind == "method"]
        # Con acciones durativas, los elementos de [ ] también se intercalan.
        timed = self.with_time
        ordered = not any(_interleaves(s.network, timed) for s in methods if s.network is not None)
        effects = self.task_effects() if ordered else {}
        for schema in methods:
            # Con control de la búsqueda, la precondición se evalúa entera en la búsqueda, y con
            # corte de métodos, el método se elige si se cumple entera.
            if schema.name in self.controlled or schema.task in self.cut:
                continue
            self.split_method(schema, static, effects if ordered else None)

    def task_effects(self) -> dict[str, frozenset[str]]:
        """Los predicados que puede cambiar cada tarea: los de las acciones e inlines a las que
        se llega al descomponerla."""
        effects: dict[str, set[str]] = {
            name: set(_changed(s.effect)) for name, s in self.schemas.items() if s.kind == "action"
        }
        for snap, (name, _) in self.snaps.items():  # una durativa: lo de su inicio y su fin
            effects.setdefault(name, set()).update(effects.get(snap, ()))
        methods = self.methods_by_task()
        for task in methods:
            effects.setdefault(task, set())
        changed = True
        while changed:
            changed = False
            for task, schemas in methods.items():
                for method in schemas:
                    assert method.network is not None
                    new = set().union(*(effects.get(c.name, ()) for c in _calls(method.network)))
                    for inline, _ in method.inlines:
                        new.update(_changed(self.schemas[inline].effect))
                    if not new <= effects[task]:
                        effects[task] |= new
                        changed = True
        return {task: frozenset(found) for task, found in effects.items()}

    def static_predicates(self) -> frozenset[str]:
        """Los predicados que no cambia ninguna acción, inline ni literal temporizado (ni son
        derivados)."""
        changed = set(self.domain.derived_predicates)
        for schema in self.schemas.values():
            if schema.kind in ("action", "inline"):
                changed.update(_changed(schema.effect))
        changed |= self.facts.by_time
        return frozenset(p.name for p in self.domain.predicates) - changed

    def split_method(
        self,
        schema: _Schema,
        static: frozenset[str],
        effects: Mapping[str, frozenset[str]] | None,
    ) -> None:
        """Separa las variables locales de un método (ver :meth:`split_locals`). Con
        ``effects`` (lo que puede cambiar cada tarea), las redes no tienen bloques sin orden."""
        assert schema.network is not None
        calls = list(_calls(schema.network))
        # Lo que puede cambiar antes de empezar cada subtarea: lo que va antes en la red.
        before: list[set[str]] = []
        if effects is not None:
            seen: set[str] = set(self.facts.by_windows | self.facts.by_time)
            inline_names = iter(name for name, _ in schema.inlines)
            for leaf in _leaves_in_order(schema.network):
                if isinstance(leaf, TaskCall):
                    before.append(set(seen))
                    seen |= effects.get(leaf.name, frozenset())
                else:
                    seen.update(_changed(self.schemas[next(inline_names)].effect))

        def movable(conjunct: Formula, index: int) -> bool:
            if _static_literal(conjunct, static):
                return True
            if effects is None or not _literal(conjunct):
                return False
            return not ({a.predicate for a in _atoms_of(conjunct)} & before[index])

        task_vars = {p.name for p in schema.parameters[: schema.task_arity]}
        inline_vars = {
            v.name
            for name, _ in schema.inlines
            for part in (self.schemas[name].precondition, self.schemas[name].effect)
            for v in _all_variables(part)
        }
        # Las de las restricciones de tiempo tampoco se eligen aparte.
        inline_vars |= {v.name for call in calls for v in _all_variables(call.constraints)}
        where: dict[str, set[int]] = {}
        for index, call in enumerate(calls):
            for arg in call.args:
                if isinstance(arg, Variable):
                    where.setdefault(arg.name, set()).add(index)
        conjuncts = list(_conjuncts(schema.precondition))
        local = {
            v: next(iter(calls_of))
            for v, calls_of in where.items()
            if len(calls_of) == 1 and v not in task_vars and v not in inline_vars
        }
        # Lo que la precondición dice de una variable local tiene que ser estático y no puede
        # mezclarla con las locales de otra subtarea.
        changed = True
        while changed:
            changed = False
            for conjunct in conjuncts:
                names = {v.name for v in _all_variables(conjunct)}
                mine = {local[v] for v in names if v in local}
                if not mine:
                    continue
                if len(mine) > 1 or not movable(conjunct, next(iter(mine))):
                    for v in names & local.keys():
                        del local[v]
                    changed = True
        if not local:
            return
        by_call: dict[int, set[str]] = {}
        for v, index in local.items():
            by_call.setdefault(index, set()).add(v)
        # Solo sirve si el método tiene más variables (que no sean de su tarea) con las que se
        # multiplicarían: si no, la auxiliar elegiría lo mismo que el método.
        own = {p.name for p in schema.parameters} - task_vars
        by_call = {i: names for i, names in by_call.items() if own - names}
        local = {v: i for v, i in local.items() if i in by_call}
        if not local:
            return
        types = {p.name: p for p in schema.parameters}
        moved_all: list[Formula] = []
        replacement: dict[int, TaskCall] = {}
        for index, names in sorted(by_call.items()):
            call = calls[index]
            moved = [c for c in conjuncts if {v.name for v in _all_variables(c)} & names]
            moved_all += moved
            interface: list[str] = []
            for part in (call, *moved):
                for variable in _all_variables(part):
                    if variable.name not in names and variable.name not in interface:
                        interface.append(variable.name)
            aux = f"{schema.name}{SEPARATOR}aux{index}"
            outer = tuple(types[v] for v in interface)
            inner = tuple(types[v] for v in sorted(names, key=list(types).index))
            self.task_parameters[aux] = outer
            self.order[(aux, "pick")] = 0
            self.schemas[f"{aux}{SEPARATOR}pick"] = _Schema(
                f"{aux}{SEPARATOR}pick",
                "method",
                (*outer, *inner),
                And(tuple(moved)),
                And(),
                aux,
                "pick",
                replace(call, immediate=False),
                len(outer),
            )
            replacement[index] = TaskCall(
                aux, tuple(Variable(v) for v in interface), False, call.immediate
            )
        removed = set(local)
        remaining = tuple(c for c in conjuncts if c not in moved_all)
        parameters = tuple(p for p in schema.parameters if p.name not in removed)
        self.schemas[schema.name] = replace(
            schema,
            parameters=parameters,
            precondition=And(remaining),
            network=_replace_calls(schema.network, replacement, iter(range(len(calls)))),
        )
        for name, _ in schema.inlines:
            inline = self.schemas[name]
            kept = tuple(p for p in inline.parameters if p.name not in removed)
            self.schemas[name] = replace(inline, parameters=kept)

    def keep_relevant(self) -> None:
        """Deja solo los esquemas de las tareas a las que se llega desde la red objetivo (por
        nombre, sin mirar los argumentos): las demás no pueden salir en ningún plan."""
        methods: dict[str, list[_Schema]] = {}
        for schema in self.schemas.values():
            if schema.kind == "method":
                methods.setdefault(schema.task, []).append(schema)
        reached = {ROOT}
        pending = [ROOT]
        while pending:
            for schema in methods.get(pending.pop(), ()):
                assert schema.network is not None
                for call in _calls(schema.network):
                    if call.name not in reached:
                        reached.add(call.name)
                        pending.append(call.name)
        relevant = {
            name: schema
            for name, schema in self.schemas.items()
            if (schema.kind == "action" and self.snaps.get(name, (name,))[0] in reached)
            or (schema.kind == "method" and schema.task in reached)
        }
        relevant.update(
            (name, schema)
            for name, schema in self.schemas.items()
            if schema.kind == "inline" and schema.owner in relevant
        )
        self.schemas = relevant

    def ground(self, domain: Domain, problem: Problem) -> tuple[GroundTask, GroundingContext]:
        # En HTN, una acción sin efectos (un nop) también hace falta para realizar su tarea.
        keep = frozenset(a.name for a in domain.actions)
        reads: dict[str, tuple[Expression, ...]] = {}
        for schema in self.schemas.values():
            if schema.reads:  # lo que lee lo que se evalúa en la búsqueda (con sus variables)
                names = {p.name for p in schema.parameters}
                reads[schema.name] = tuple(
                    term
                    for term in dict.fromkeys(schema.reads)
                    if all(v.name in names for v in _all_variables(term))
                )
        if self.compiled is not None or self.world is not None:
            # Con el tiempo discretizado, las restricciones se comparan con el reloj.
            clock = (FluentTerm(TIL_CLOCK, ()),) if self.world is not None else ()
            for schema in self.schemas.values():
                if schema.network is not None:  # lo que leen las restricciones de tiempo de su red
                    values = [c.value for call in _calls(schema.network) for c in call.constraints]
                    if values:
                        values += clock
                    reads[schema.name] = (*reads.get(schema.name, ()), *values)
        if self.compiled is None:
            if self.world is None:
                return ground_with_context(domain, problem, reads, keep=keep)
            # Como en las tareas con procesos de PDDL; el ?start de las inlines lo da la búsqueda.
            targeted = frozenset({START_POINT}) if self.points else frozenset()
            problem = replace(problem, metric=None)
            return ground_with_context(domain, problem, reads, targeted, keep=keep)
        reads.update(self.compiled.extra_reads)
        return ground_with_context(
            domain,
            replace(problem, metric=None),  # como en las tareas temporales de PDDL
            reads,
            self.compiled.extra_targeted,
            keep=keep,
        )

    def demand(self) -> dict[str, set[Adornment]]:
        """Los adornamientos de cada tarea (compuesta o primitiva) a los que se llega desde la
        red objetivo: qué posiciones de sus argumentos pueden llegarle ligadas."""
        methods = self.methods_by_task()
        static = self.static_predicates()
        result: dict[str, set[Adornment]] = {ROOT: {frozenset()}}
        pending: list[tuple[str, Adornment]] = [(ROOT, frozenset())]
        while pending:
            task, bound = pending.pop()
            for schema in methods.get(task, ()):
                for demand in _demands(schema, bound, static):
                    known = result.setdefault(demand.call.name, set())
                    if demand.bound not in known:
                        known.add(demand.bound)
                        pending.append((demand.call.name, demand.bound))
        return result

    def methods_by_task(self) -> dict[str, list[_Schema]]:
        methods: dict[str, list[_Schema]] = {}
        for schema in self.schemas.values():
            if schema.kind == "method":
                methods.setdefault(schema.task, []).append(schema)
        return methods

    def composition(self, origin: dict[str, str | None]) -> tuple[Domain, Problem]:
        """La pasada de la composición relajada, guiada por la demanda (como los *magic sets*
        de Datalog).

        Cada tarea, compuesta o primitiva, se copia por cada adornamiento con el que se la
        llama, y cada copia exige su hecho ``@want``: que alguien la pida con esos argumentos.
        Por cada subtarea de un método hay una regla más (``…@want<k>``) que la pide con lo
        que ligan los argumentos ligados de su tarea y los átomos de la precondición
        conectados con ella. Así una variable que solo recibe su valor desde arriba (el
        destino de un camino, una constante que pasa el método) no se prueba con todos los
        objetos de su tipo. ``origin`` recibe el esquema original de cada copia (``None``
        en las reglas de la demanda).
        """
        demand = self.demand()
        static = self.static_predicates()
        predicates = list(self.domain.predicates)
        predicates += [Predicate(_aux(DONE, t), p) for t, p in self.task_parameters.items()]
        for task, adornments in demand.items():
            parameters = self.task_parameters.get(task)
            if parameters is None:
                parameters = self.schemas[task].parameters
            predicates += [
                Predicate(_want(task, bound), tuple(parameters[j] for j in sorted(bound)))
                for bound in adornments
            ]
        actions = []
        for schema in self.schemas.values():
            done = Atom(_aux(DONE, schema.name), schema.variables)
            if schema.kind == "action":
                # Una acción durativa la realiza su fin (que exige su inicio).
                task, is_end = self.snaps.get(schema.name, (schema.name, True))
                if task == schema.name:
                    predicates.append(Predicate(done.predicate, schema.parameters))
                done = Atom(_aux(DONE, task), schema.variables)
                effect = And((schema.effect, done)) if is_end else schema.effect
                for bound in demand.get(task, ()):
                    want = Atom(_want(task, bound), _at(schema.variables, bound))
                    name = _adorned(schema.name, bound)
                    origin[name] = schema.name
                    precondition = And((want, schema.precondition))
                    actions.append(Action(name, schema.parameters, precondition, effect))
            elif schema.kind == "method":
                assert schema.network is not None
                applied = Atom(_aux(APPLIED, schema.name), schema.variables)
                predicates.append(Predicate(applied.predicate, schema.parameters))
                subtasks = tuple(
                    Atom(_aux(DONE, call.name), call.args) for call in _calls(schema.network)
                )
                task_done = Atom(_aux(DONE, schema.task), schema.variables[: schema.task_arity])
                inlines = tuple(
                    Atom(_aux(DONE, inline), schema.variables)
                    for inline, never_fails in schema.inlines
                    if not never_fails
                )
                result = When(And(inlines), task_done) if inlines else task_done
                for bound in demand.get(schema.task, ()):
                    want = Atom(_want(schema.task, bound), _at(schema.variables, bound))
                    name = _adorned(schema.name, bound)
                    origin[name] = schema.name
                    started = And((want, schema.precondition))
                    rule = f"{name}{SEPARATOR}pre"
                    if schema.inlines:
                        # Lo que añade una inline puede hacer falta en las tareas que van
                        # detrás: el método empieza (@applied, que exigen sus inlines) con su
                        # precondición y se realiza con sus tareas.
                        origin[rule] = None
                        # Con lo que capturan sus bind para las inlines (ver add_method).
                        begun = And((applied, schema.effect))
                        actions.append(Action(rule, schema.parameters, started, begun))
                        precondition = And((applied, *subtasks))
                        actions.append(Action(name, schema.parameters, precondition, result))
                    else:
                        precondition = And((want, schema.precondition, *subtasks))
                        actions.append(Action(name, schema.parameters, precondition, result))
                    if schema.task in self.cut:
                        # Con corte, también las que solo cumplen la precondición.
                        self.precondition_rules[rule] = schema.name
                        if not schema.inlines:
                            origin[rule] = None
                            actions.append(Action(rule, schema.parameters, started, And()))
                    for item in _demands(schema, bound, static):
                        rule = f"{name}{SEPARATOR}{WANT[1:]}{item.index}"
                        origin[rule] = None
                        asked = Atom(
                            _want(item.call.name, item.bound), _at(item.call.args, item.bound)
                        )
                        body = (want, *item.atoms)
                        used = {v.name for part in (*body, asked) for v in _variables_of(part)}
                        parameters = tuple(p for p in schema.parameters if p.name in used)
                        actions.append(Action(rule, parameters, And(body), asked))
            else:
                predicates.append(Predicate(done.predicate, schema.parameters))
                applied = Atom(_aux(APPLIED, schema.owner), schema.variables)
                origin[schema.name] = schema.name
                precondition = And((schema.precondition, applied))
                effect = And((schema.effect, done))
                actions.append(Action(schema.name, schema.parameters, precondition, effect))
        for action in (*self.literals, *self.unfixed(), *self.world_actions):
            origin[action.name] = None
            actions.append(action)
        domain = replace(
            self.domain, predicates=tuple(predicates), actions=tuple(actions), tasks=()
        )
        root = Atom(_want(ROOT, frozenset()), ())
        return domain, replace(self.problem, init=self.problem.init | {root})

    def unfixed(self) -> Iterator[Action]:
        """Una acción auxiliar por cada predicado que va por sus intervalos, para que el grounder
        no dé sus hechos por fijos: son ciertos en el estado inicial, pero dependen del tiempo."""
        for predicate in self.domain.predicates:
            if predicate.name in self.facts.by_windows:
                atom = Atom(predicate.name, tuple(p.variable for p in predicate.parameters))
                name = _aux(WINDOW, predicate.name)
                yield Action(name, predicate.parameters, atom, Not(atom))

    def restricted(self, allowed: set[TaskKey]) -> tuple[Domain, Problem]:
        """La pasada de la tarea, con solo las instancias de ``allowed``."""
        predicates = list(self.domain.predicates)
        actions = []
        for schema in self.schemas.values():
            condition = Atom(_aux(ALLOWED, schema.name), schema.variables)
            predicates.append(Predicate(condition.predicate, schema.parameters))
            precondition = And((schema.precondition, condition))
            effect = schema.effect
            split = self.split.get(schema.name)
            if split:
                # Los when que se aplican en la búsqueda, aparte: la acción auxiliar no es un
                # paso, pero da sus efectos a la alcanzabilidad y a la composición relajada.
                effect, only = _split(effect, split)
                name = _aux(WHEN, schema.name)
                actions.append(Action(name, schema.parameters, precondition, only))
            actions.append(Action(schema.name, schema.parameters, precondition, effect))
        actions += [*self.literals, *self.unfixed(), *self.world_actions]
        facts = {
            Atom(_aux(ALLOWED, name), tuple(Constant(arg) for arg in args))
            for name, args in allowed
        }
        domain = replace(
            self.domain, predicates=tuple(predicates), actions=tuple(actions), tasks=()
        )
        return domain, replace(self.problem, init=self.problem.init | facts)

    def select(
        self, by_key: Mapping[TaskKey, list[int]], context: GroundingContext | None = None
    ) -> _Selection:
        """Lo que sirve de las acciones de ``by_key`` (sus índices por nombre y argumentos).
        Con ``context`` (en la última pasada), con las restricciones de tiempo de las redes."""
        primitive: dict[TaskKey, tuple[int, ...]] = {}
        ends: dict[TaskKey, tuple[int, ...]] = {}
        candidates: dict[int, MethodInstance] = {}
        for (name, args), indices in by_key.items():
            schema = self.schemas[name]
            if name in self.snaps:
                task, is_end = self.snaps[name]
                other = by_key.get((_other_snap(name), args))
                if other:  # vale si puede empezar y terminar
                    (ends if is_end else primitive)[(task, args)] = tuple(indices)
            elif schema.kind == "action":
                primitive[(name, args)] = tuple(indices)
            elif schema.kind == "method":
                instance = self.instance(schema, args, by_key, schema.task in self.cut, context)
                if instance is not None:
                    for index in indices:  # una por disyunto de la precondición
                        candidates[index] = instance
        valid = _realizable(primitive, candidates)
        reachable = _reachable_from((ROOT, ()), candidates, valid)
        # Las de las tareas con corte se quedan aunque no se puedan realizar: si su
        # precondición se cumple, descartan los métodos siguientes (ver composed).
        used = {
            i: inst
            for i, inst in candidates.items()
            if (i in valid or inst.task[0] in self.cut) and inst.task in reachable
        }
        inlines = {
            index
            for instance in used.values()
            for leaf in leaves(instance.network)
            if isinstance(leaf, GroundInlineLeaf)
            for index in leaf.actions
        }
        return _Selection(
            {key: indices for key, indices in primitive.items() if key in reachable},
            used,
            inlines,
            reachable,
            {key: indices for key, indices in ends.items() if key in reachable},
        )

    def instance(
        self,
        schema: _Schema,
        args: tuple[str, ...],
        by_key: Mapping[TaskKey, list[int]],
        blocking: bool = False,
        context: GroundingContext | None = None,
    ) -> MethodInstance | None:
        """El método instanciado, o ``None`` si alguna de sus inlines no tiene instancia o el
        valor de una de sus restricciones de tiempo no está definido. Con
        ``blocking`` (un método de una tarea con corte), una inline sin instancia queda como
        una inline sin acciones, que no se puede aplicar."""
        assert schema.network is not None
        binding = dict(zip((p.name for p in schema.parameters), args, strict=True))
        inlines = iter(schema.inlines)
        calls: list[GroundTaskLeaf] = []  # las tareas, en el orden escrito

        def instantiate(network: Network) -> GroundNetwork | None:
            if isinstance(network, TaskCall):
                key = (network.name, tuple(_value(arg, binding) for arg in network.args))
                timing = -1
                if context is not None and network.constraints:
                    constraints = []
                    for item in network.constraints:
                        value = context.expression(item.value, binding)
                        if value is None:
                            return None
                        constraints.append(
                            GroundTimeConstraint(item.variable, item.comparator, value)
                        )
                    timing = self.timings.setdefault(tuple(constraints), len(self.timings))
                same = (key, network.immediate, timing)
                leaf = self.leaves.get(same)
                if leaf is None:
                    leaf = self.leaves[same] = GroundTaskLeaf(key, network.immediate, timing=timing)
                calls.append(leaf)
                return leaf
            if isinstance(network, Inline):
                indices = by_key.get((next(inlines)[0], args))
                if not indices:
                    return GroundInlineLeaf((), network.immediate) if blocking else None
                return GroundInlineLeaf(tuple(indices), network.immediate)
            children = []
            for child in network.children:
                ground = instantiate(child)
                if ground is None:
                    return None
                children.append(ground)
            if isinstance(network, Permutation):
                return permutation(children)
            if isinstance(network, Parallel) and self.with_time:
                return overlap(children)
            return sequence(children)  # Sequence y Parallel ([ ] es una secuencia en lo clásico)

        network = instantiate(schema.network)
        if network is None:
            return None
        task = (schema.task, args[: schema.task_arity])
        written = _written_positions(network, calls)
        return MethodInstance(task, schema.method, tuple(binding.items()), network, written)

    def assemble(
        self,
        ground: GroundTask,
        context: GroundingContext,
        selection: _Selection,
        auxiliary: Mapping[TaskKey, list[int]],
        literals: list[int],
        world: GroundWorld | None = None,
    ) -> HTNGrounding:
        kept = sorted([*selection.actions(), *literals])
        renumber = {old: new for new, old in enumerate(kept)}
        actions = []
        when_effects: dict[int, GroundAction] = {}
        for old in kept:
            action = ground.actions[old]
            free = old in selection.instances or old in selection.inlines
            actions.append(replace(action, index=renumber[old], cost=0.0 if free else action.cost))
            effects = auxiliary.get((_aux(WHEN, action.name), action.args))
            if effects:
                when_effects[renumber[old]] = ground.actions[effects[0]]
        notes = (*ground.notes, *self.facts.notes)
        task = replace(ground, actions=tuple(actions), notes=notes)
        instances = {
            renumber[i]: replace(instance, network=_renumbered(instance.network, renumber))
            for i, instance in selection.instances.items()
        }
        methods: dict[TaskKey, list[int]] = {}
        for index, instance in sorted(
            instances.items(),
            key=lambda item: (self.order[(item[1].task[0], item[1].name)], item[0]),
        ):
            methods.setdefault(instance.task, []).append(index)
        for key, indices in methods.items():
            if key[0] in self.random:
                methods[key] = _shuffled(key, indices, instances)
        temporal = (
            None
            if self.compiled is None
            else temporal_task(task, context, self.compiled, self.problem, self.literal_times)
        )
        if temporal is not None and temporal.linear is not None and self.points:
            # Aquí, para que con efectos continuos vaya al tiempo discretizado (ver ground_htn).
            raise UnsupportedFeatureError(
                "todavía no se admite guardar instantes en funciones en un dominio con efectos "
                "continuos o duraciones variables usadas en los efectos"
            )
        return HTNGrounding(
            task,
            {key: tuple(renumber[i] for i in v) for key, v in selection.primitive.items()},
            {key: tuple(indices) for key, indices in methods.items()},
            instances,
            frozenset(renumber[i] for i in selection.inlines),
            writing=frozenset(
                renumber[i] for i in selection.inlines if ground.actions[i].name in self.writing
            ),
            spelling=dict((*self.domain.spelling, *self.problem.spelling)),
            cut=frozenset(self.cut),
            control=self.search_control(task),
            when_effects=when_effects,
            ends={key: tuple(renumber[i] for i in v) for key, v in selection.ends.items()},
            temporal=temporal,
            windows=self.facts.windows,
            doubt=self.facts.doubt,
            points=self.points,
            calendar=self.problem.calendar,
            timings=tuple(self.timings),
            world=world,
            til_times=self.til_times,
            snaps=dict(self.snaps) if world is not None else {},
            delta=self.delta,
            makespan_metric=(
                self.problem.metric is not None
                and self.problem.metric.direction == "minimize"
                and isinstance(self.problem.metric.expression, TotalTime)
            ),
            continuous=self.continuous,
        )

    def search_whens(self) -> None:
        """Elige los ``when`` con variables propias que se aplican en la búsqueda, con sus
        ligaduras en el orden de HPDL (ver :mod:`pyplanner.grounding.htn_control`): los que
        llevan un corte o ``:sortby`` en su condición, los que asignan (``assign``, ``scale-up``,
        ``scale-down``: la última ligadura es la que vale) y los que añaden hechos con orden. Los
        demás se instancian como un ``forall`` sobre el ``when``."""
        static = self.static_predicates()
        ordered = {p for c in self.controlled.values() for p in cut_predicates(c.formula)}
        for records in self.own.values():
            ordered.update(p for record in records for p in cut_predicates(record.condition))
        if self.reading:  # siadex.get_lunifiers da los hechos de cualquiera, en su orden
            ordered.update(p.name for p in self.domain.predicates)
        self.ordered = frozenset(ordered - static)
        for name, records in self.own.items():
            if name not in self.schemas:
                continue
            parameters, atoms = self.added[name]
            chosen: list[tuple[int, ControlledWhen]] = []
            for index, record in enumerate(records):
                added = added_atoms(record.written)
                needed = has_control(record.condition) or _assigns(record.effect)
                if not needed and not any(atom.predicate in self.ordered for atom in added):
                    continue
                ranks = tuple(next(i for i, a in enumerate(atoms) if a is atom) for atom in added)
                when = ControlledWhen(
                    record.condition,
                    record.effect,
                    parameters,
                    record.variables,
                    ranks,
                    self.guards.get(name),
                )
                chosen.append((index, when))
            if chosen:
                self.split[name] = frozenset(index for index, _ in chosen)
                self.whens[name] = tuple(when for _, when in chosen)

    def search_control(self, task: GroundTask) -> Control | None:
        """El control de la búsqueda de las fórmulas con corte o ``:sortby`` y de los ``when``
        que se aplican en la búsqueda, si los hay."""
        if not self.controlled and not self.whens:
            return None
        ordered = self.ordered
        effects = {
            name: (parameters, atoms)
            for name, (parameters, atoms) in self.added.items()
            if any(atom.predicate in ordered for atom in atoms)
        }
        return Control(
            self.controlled, effects, ordered, task, self.domain, self.problem, self.whens
        )


#: La semilla con la que se barajan los métodos de las tareas ``:random``: SIADEX los baraja
#: con la hora, y así cada ejecución da el mismo plan.
RANDOM_SEED = 0


def _shuffled(
    key: TaskKey, indices: list[int], instances: Mapping[int, MethodInstance]
) -> list[int]:
    """Los métodos de una instancia de una tarea ``:random`` en un orden barajado: los métodos
    (por nombre) se barajan con una semilla que depende de :data:`RANDOM_SEED` y de la
    instancia, y las instancias de cada método conservan su orden."""
    names = list(dict.fromkeys(instances[i].name for i in indices))
    Random(f"{RANDOM_SEED}:{key[0]}:{' '.join(key[1])}").shuffle(names)
    position = {name: k for k, name in enumerate(names)}
    return sorted(indices, key=lambda i: position[instances[i].name])


def _demands(schema: _Schema, bound: Adornment, static: frozenset[str]) -> Iterator[_Demand]:
    """Lo que recibe ligado cada subtarea de un método cuando su tarea llega con los
    argumentos de ``bound`` ligados.

    Una variable de la subtarea queda ligada si es de esos argumentos de la tarea, una
    constante, o si la liga una **consulta** de la precondición: un átomo estático (o una
    igualdad) de la conjunción exterior con algún argumento ya ligado, como
    ``(vecino ?desde ?siguiente)`` con ``?desde`` ligado. Las consultas se encadenan, pero solo
    las conectadas con la subtarea. Un átomo que no consulta nada (uno que cambia con el estado
    y que en la relajación es cierto casi siempre, o uno sin argumentos ligados) no liga: sus
    combinaciones serían muchas más que las que se pueden realizar, y esa posición se instancia
    de abajo arriba, como sin la demanda.
    """
    assert schema.network is not None
    names = {p.name for p in schema.parameters}
    known = {schema.parameters[j].name for j in bound}
    atoms = list(_necessary_atoms(schema.precondition, names))
    lookups = [
        a for a in atoms if isinstance(a, Equals) or (isinstance(a, Atom) and a.predicate in static)
    ]
    for index, call in enumerate(_calls(schema.network)):
        component = {
            arg.name for arg in call.args if isinstance(arg, Variable) and arg.name not in known
        }
        changed = True
        while changed:
            changed = False
            for atom in atoms:
                variables = {v.name for v in _variables_of(atom)}
                if variables & component and not variables - known <= component:
                    component |= variables - known
                    changed = True
        chosen: list[Formula] = []
        bound_here = set(known)
        changed = True
        while changed:
            changed = False
            for atom in lookups:
                if atom in chosen:
                    continue
                variables = {v.name for v in _variables_of(atom)}
                if not variables <= bound_here | component or variables <= bound_here:
                    continue
                if _has_constant(atom) or variables & bound_here or _generates(atom, static):
                    chosen.append(atom)
                    bound_here |= variables
                    changed = True
        call_bound = frozenset(
            j
            for j, arg in enumerate(call.args)
            if isinstance(arg, Constant) or arg.name in bound_here
        )
        yield _Demand(index, call, tuple(chosen), call_bound)


def _generates(formula: Formula, static: frozenset[str]) -> bool:
    """Si un átomo estático de una sola variable la liga, sin nada ligado: sus valores son los
    de sus hechos, nunca más que los objetos de su tipo (``(es-base ?b)``)."""
    if not isinstance(formula, Atom) or formula.predicate not in static:
        return False
    return len(formula.args) == 1 and isinstance(formula.args[0], Variable)


def _has_constant(formula: Formula) -> bool:
    if isinstance(formula, Atom):
        return any(isinstance(arg, Constant) for arg in formula.args)
    if isinstance(formula, Equals):
        return isinstance(formula.left, Constant) or isinstance(formula.right, Constant)
    return False


def _necessary_atoms(formula: Formula, names: set[str]) -> Iterator[Formula]:
    """Los átomos y las igualdades de la conjunción exterior de una fórmula cuyos argumentos
    son constantes o parámetros: se cumplen siempre que se cumple la fórmula."""
    if isinstance(formula, And):
        for arg in formula.args:
            yield from _necessary_atoms(cast(Formula, arg), names)
    elif isinstance(formula, (Atom, Equals)) and all(
        v.name in names for v in _variables_of(formula)
    ):
        yield formula


def _variables_of(formula: Formula | Effect) -> Iterator[Variable]:
    """Las variables de un átomo o una igualdad."""
    if isinstance(formula, Atom):
        args: tuple[Term, ...] = formula.args
    elif isinstance(formula, Equals):
        args = (formula.left, formula.right)
    else:
        return
    yield from (arg for arg in args if isinstance(arg, Variable))


def _at(args: tuple[Term, ...], bound: Adornment) -> tuple[Term, ...]:
    return tuple(args[j] for j in sorted(bound))


def _by_key(ground: GroundTask) -> dict[TaskKey, list[int]]:
    by_key: dict[TaskKey, list[int]] = {}
    for action in ground.actions:
        by_key.setdefault((action.name, action.args), []).append(action.index)
    return by_key


def _replace_calls(
    network: Network, replacement: Mapping[int, TaskCall], indices: Iterator[int]
) -> Network:
    """La red con la tarea k-ésima (en el orden de :func:`_calls`) cambiada por
    ``replacement[k]``, si está."""
    if isinstance(network, TaskCall):
        return replacement.get(next(indices), network)
    if isinstance(network, Inline):
        return network
    children = tuple(_replace_calls(child, replacement, indices) for child in network.children)
    return replace(network, children=children)


def _split(effect: Effect, indices: frozenset[int]) -> tuple[Effect, Effect]:
    """El efecto sin los ``when`` con variables propias de ``indices`` y solo con ellos (con
    las condiciones de los ``when`` que los envuelven)."""
    if isinstance(effect, _OwnWhen) and effect.index in indices:
        return And(), effect
    if isinstance(effect, And):
        parts = [_split(cast(Effect, arg), indices) for arg in effect.args]
        return And(tuple(rest for rest, _ in parts)), And(tuple(only for _, only in parts))
    if isinstance(effect, When):
        rest, only = _split(effect.arg, indices)
        return replace(effect, arg=rest), replace(effect, arg=only)
    return effect, And()


def _assigns(effect: Effect) -> bool:
    """``True`` si el efecto asigna una variable numérica (con ``assign``, ``scale-up`` o
    ``scale-down``): de varias ligaduras, vale la última."""
    return any(
        isinstance(item, NumericEffect) and item.op not in ("increase", "decrease")
        for item in _all_nodes(effect)
    )


def _other_snap(name: str) -> str:
    """El nombre de la acción de fin de una de inicio, y al revés."""
    base, _, kind = name.rpartition(SEPARATOR)
    return f"{base}{SEPARATOR}{START if kind == END else END}"


def _maintained(effect: Effect) -> Iterator[Maintain | Release]:
    """Los ``:maintain`` y sus liberaciones de un efecto (también los condicionales)."""
    if isinstance(effect, (Maintain, Release)):
        yield effect
    elif isinstance(effect, And):
        for arg in effect.args:
            yield from _maintained(cast(Effect, arg))
    elif isinstance(effect, (ForallEffect, When)):
        yield from _maintained(effect.arg)


def _unprotected(effect: Effect) -> Effect:
    """El efecto sin ``:maintain``: el literal y su hecho de protección (ver
    :meth:`_Builder.protect`). Sin ``:maintain``, el mismo objeto."""
    if isinstance(effect, Maintain):
        mark = Atom(_aux(PROTECTED, effect.atom.predicate), effect.atom.args)
        return And((effect.atom, mark))
    if isinstance(effect, Release):
        return Not(Atom(_aux(PROTECTED, effect.atom.predicate), effect.atom.args))
    if isinstance(effect, And):
        args = tuple(_unprotected(cast(Effect, arg)) for arg in effect.args)
        same = all(new is old for new, old in zip(args, effect.args, strict=True))
        return effect if same else And(args)
    if isinstance(effect, (ForallEffect, When)):
        arg = _unprotected(effect.arg)
        return effect if arg is effect.arg else replace(effect, arg=arg)
    return effect


def _guards(
    effect: Effect, protected: frozenset[str], released: set[tuple[str, tuple[Term, ...]]]
) -> Iterator[Formula]:
    """Lo que tiene que cumplirse para que el efecto no borre un literal protegido."""
    if isinstance(effect, Not) and isinstance(effect.arg, Atom):
        atom = effect.arg
        if atom.predicate in protected and (atom.predicate, atom.args) not in released:
            yield Not(Atom(_aux(PROTECTED, atom.predicate), atom.args))
    elif isinstance(effect, And):
        for arg in effect.args:
            yield from _guards(cast(Effect, arg), protected, released)
    elif isinstance(effect, When):
        for guard in _guards(effect.arg, protected, released):
            yield Or((Not(effect.condition), guard))
    elif isinstance(effect, ForallEffect):
        for guard in _guards(effect.arg, protected, released):
            yield Forall(effect.parameters, guard)


def _interleaves(network: Network, timed: bool) -> bool:
    """``True`` si la red tiene algún bloque cuyas tareas se pueden intercalar: ``< >`` y, en
    una tarea con acciones durativas (``timed``), ``[ ]``."""
    if isinstance(network, Permutation) or (timed and isinstance(network, Parallel)):
        return True
    if isinstance(network, (Sequence, Parallel)):
        return any(_interleaves(child, timed) for child in network.children)
    return False


def _leaves_in_order(network: Network) -> Iterator[TaskCall | Inline]:
    """Las tareas e inlines de una red sin bloques sin orden, en el orden en que se ejecutan."""
    if isinstance(network, (TaskCall, Inline)):
        yield network
    else:
        for child in network.children:
            yield from _leaves_in_order(child)


def _literal(formula: Formula) -> bool:
    """``True`` si es un átomo, una igualdad o la negación de uno de los dos."""
    if isinstance(formula, Not):
        formula = formula.arg
    return isinstance(formula, (Atom, Equals))


def _atoms_of(formula: Formula) -> Iterator[Atom]:
    if isinstance(formula, Not):
        formula = formula.arg
    if isinstance(formula, Atom):
        yield formula


def _conjuncts(formula: Formula) -> Iterator[Formula]:
    """Las partes de la conjunción exterior de una fórmula (sin las conjunciones vacías)."""
    if isinstance(formula, And):
        for arg in formula.args:
            yield from _conjuncts(cast(Formula, arg))
    else:
        yield formula


def _static_literal(formula: Formula, static: frozenset[str]) -> bool:
    """``True`` si es un átomo de un predicado estático, una igualdad o la negación de uno de
    los dos: vale lo mismo en cualquier estado."""
    if isinstance(formula, Not):
        formula = formula.arg
    if isinstance(formula, Atom):
        return formula.predicate in static
    return isinstance(formula, Equals)


def _all_nodes(node: object) -> Iterator[object]:
    """Todos los nodos de una fórmula, un efecto o una red (y de tuplas de ellos)."""
    if isinstance(node, (tuple, list)):
        for item in node:
            yield from _all_nodes(item)
    elif hasattr(node, "__dataclass_fields__"):
        yield node
        for name in node.__dataclass_fields__:
            yield from _all_nodes(getattr(node, name))


def _all_variables(node: object) -> Iterator[Variable]:
    """Todas las variables que aparecen en una fórmula, un efecto o una tarea (también las de
    los cuantificadores, por prudencia)."""
    if isinstance(node, Variable):
        yield node
    elif isinstance(node, (tuple, list)):
        for item in node:
            yield from _all_variables(item)
    elif hasattr(node, "__dataclass_fields__"):
        for name in node.__dataclass_fields__:
            yield from _all_variables(getattr(node, name))


def _changed(effect: Effect) -> Iterator[str]:
    """Los predicados que añade o borra un efecto (también en los condicionales)."""
    if isinstance(effect, Atom):
        yield effect.predicate
    elif isinstance(effect, Not) and isinstance(effect.arg, Atom):
        yield effect.arg.predicate
    elif isinstance(effect, And):
        for arg in effect.args:
            yield from _changed(cast(Effect, arg))
    elif isinstance(effect, (ForallEffect, When)):
        yield from _changed(effect.arg)


def _calls(network: Network) -> Iterator[TaskCall]:
    """Las tareas de una red."""
    if isinstance(network, TaskCall):
        yield network
    elif isinstance(network, (Sequence, Parallel, Permutation)):
        for child in network.children:
            yield from _calls(child)


def _written_positions(network: GroundNetwork, calls: list[GroundTaskLeaf]) -> tuple[int, ...]:
    """La posición en ``calls`` (las tareas en el orden escrito) de cada tarea de ``network``,
    o ``()`` si están en el mismo orden. Dos tareas iguales (con las mismas restricciones y la
    misma ``!``) se pueden intercambiar."""
    found = [leaf for leaf in leaves(network) if isinstance(leaf, GroundTaskLeaf)]
    if found == calls:
        return ()
    free = list(range(len(calls)))
    positions = []
    for leaf in found:
        position = next(i for i in free if calls[i] == leaf)
        free.remove(position)
        positions.append(position)
    return tuple(positions)


def _writes(effect: Effect) -> bool:
    """Si un efecto escrito cambia algo: si no es vacío (``()``, ``(and)``, ``(and (and))``),
    aunque la instanciación le quite lo que nadie lee."""
    if isinstance(effect, And):
        return any(_writes(cast(Effect, part)) for part in effect.args)
    return True


def _inlines(network: Network) -> Iterator[Inline]:
    """Las inlines de una red, en el orden en que las numera :meth:`_Builder.instantiate`."""
    if isinstance(network, Inline):
        yield network
    elif isinstance(network, (Sequence, Parallel, Permutation)):
        for child in network.children:
            yield from _inlines(child)


def _value(term: Term, binding: Mapping[str, str]) -> str:
    return binding[term.name] if isinstance(term, Variable) else term.name


def _realizable(
    primitive: Mapping[TaskKey, tuple[int, ...]], candidates: Mapping[int, MethodInstance]
) -> set[int]:
    """Los métodos cuyas tareas se pueden realizar todas (de abajo arriba, hasta el punto
    fijo): una primitiva, si tiene acciones; una compuesta, si tiene algún método realizable.

    Cada método espera a las tareas de su red que aún no se sabe realizar; cuando se sabe
    realizar una, se descuenta de los métodos que la esperan.
    """
    waiting: dict[TaskKey, list[int]] = {}
    missing: dict[int, int] = {}
    ready: list[int] = []
    for index, instance in candidates.items():
        keys = {
            leaf.key
            for leaf in leaves(instance.network)
            if isinstance(leaf, GroundTaskLeaf) and leaf.key not in primitive
        }
        for key in keys:
            waiting.setdefault(key, []).append(index)
        missing[index] = len(keys)
        if not keys:
            ready.append(index)
    valid: set[int] = set()
    done: set[TaskKey] = set()
    while ready:
        index = ready.pop()
        valid.add(index)
        task = candidates[index].task
        if task in done:
            continue
        done.add(task)
        for other in waiting.get(task, ()):
            missing[other] -= 1
            if missing[other] == 0:
                ready.append(other)
    return valid


def _reachable_from(
    root: TaskKey, candidates: Mapping[int, MethodInstance], valid: set[int]
) -> set[TaskKey]:
    """Las tareas que se alcanzan desde ``root`` por métodos realizables."""
    methods_of: dict[TaskKey, list[MethodInstance]] = {}
    for index, instance in candidates.items():
        if index in valid:
            methods_of.setdefault(instance.task, []).append(instance)
    seen = {root}
    pending = [root]
    while pending:
        key = pending.pop()
        for instance in methods_of.get(key, ()):
            for leaf in leaves(instance.network):
                if isinstance(leaf, GroundTaskLeaf) and leaf.key not in seen:
                    seen.add(leaf.key)
                    pending.append(leaf.key)
    return seen


def _renumbered(network: GroundNetwork, renumber: Mapping[int, int]) -> GroundNetwork:
    if isinstance(network, GroundTaskLeaf):
        return network
    if isinstance(network, GroundInlineLeaf):
        return GroundInlineLeaf(
            tuple(renumber[i] for i in network.actions if i in renumber), network.immediate
        )
    children = tuple(_renumbered(child, renumber) for child in network.children)
    return rebuilt(network, children)


__all__ = [
    "EMPTY",
    "ROOT",
    "SEPARATOR",
    "GroundInlineLeaf",
    "GroundNetwork",
    "GroundOverlap",
    "GroundPermutation",
    "GroundRunningLeaf",
    "GroundSpan",
    "GroundTimeConstraint",
    "GroundSequence",
    "GroundTaskLeaf",
    "HTNGrounding",
    "MethodInstance",
    "ground_htn",
    "leaves",
    "lower_effect",
    "lower_formula",
    "overlap",
    "permutation",
    "rebuilt",
    "sequence",
]
