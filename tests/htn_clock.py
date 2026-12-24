"""Oráculo y comprobador del tiempo de HPDL en el reloj (con procesos y eventos).

* **Oráculo** (:func:`grid_plan`): una búsqueda exhaustiva en anchura sobre la misma tarea, sin
  la poda de las esperas de la búsqueda. En cada estado, los pasos de la red y una espera de un
  paso fijo (la rejilla), hasta un horizonte. Solo respeta lo que es de la semántica: no se espera
  con la red vacía ni con una tarea inmediata elegible. Si encuentra un plan, la búsqueda tiene
  que encontrar uno: saltar solo a los instantes que importan no pierde planes.
* **Comprobador** (:func:`check_times`): no usa el grounding ni la búsqueda. Parte del AST y del
  plan escrito (los instantes, las duraciones y la descomposición). Los instantes de los métodos y
  los fines de las tareas compuestas no salen en el plan: busca unos que lo cumplan todo. Las
  restricciones son de diferencias (una red temporal simple), y las resuelve Bellman-Ford.

  - Una tarea compuesta es un intervalo: empieza con su método, que va antes que lo de dentro y
    después que lo que la precede en ``( )``; acaba después que lo de dentro.
  - En ``( )``, cada elemento empieza después de que acabe el anterior; una tarea inmediata, como
    mucho ε después. ``[ ]`` no ordena nada.
  - Un instante guardado por una inline es el del método de su tarea; al empezar una durativa,
    ``?end`` es su inicio más su duración.

  El mundo (procesos, eventos, literales temporizados, inlines que esperan) no lo mira: lo
  comprueba la simulación con un paso menor, y VAL en las jerarquías planas.

Admite lo que generan las pruebas (:func:`random_clock_problem`): nombres distintos en cada red,
``(m)`` guardado solo por una inline de la tarea ``A`` y consultado detrás en la misma red, y
``(n)``, guardado por ``calentar``, consultado solo en tareas primitivas.
"""

import random
from collections import deque
from dataclasses import replace

from pyplanner.grounding.discrete import EPSILON, WAIT, WAIT_UNTIL
from pyplanner.grounding.htn import EMPTY
from pyplanner.grounding.htn_discrete import DiscreteHTNTask
from pyplanner.grounding.htn_task import HTNState, eligible
from pyplanner.loader.ast import (
    Arithmetic,
    Domain,
    FluentTerm,
    Inline,
    Network,
    Number,
    NumericEffect,
    Parallel,
    Problem,
    Sequence,
    TaskCall,
    TimeConstraint,
)
from pyplanner.plan import Plan

TOLERANCE = 1e-6

# --- Problemas al azar ---------------------------------------------------------------------------

DOMAIN = """
(define (domain reloj)
  (:requirements :typing :fluents :htn-expansion :durative-actions :time
    :negative-preconditions :timed-initial-literals)
  (:predicates (abierto) (lleno) (servido) (luz))
  (:functions (nivel) (m) (n))
  (:process llenar :parameters () :precondition (abierto)
    :effect (increase (nivel) (* #t 1)))
  (:event rebosa :parameters () :precondition (and (abierto) (>= (nivel) LIMIT))
    :effect (and (not (abierto)) (lleno)))
  (:action abrir :parameters () :precondition (not (abierto)) :effect (abierto))
  (:action cerrar :parameters () :precondition (abierto) :effect (not (abierto)))
  (:action servir :parameters () :precondition () :effect (servido))
  (:durative-action calentar :parameters () :duration (= ?duration DURATION)
    :condition () :effect (at start (assign (n) ?end)))
  TASKS)
"""

PRIMITIVES = ("abrir", "cerrar", "servir", "calentar")


#: El evento que añade ``til_event``: al encenderse la luz (un literal temporizado), el nivel sube
#: 2 de golpe, una vez.
DAWN = """(:event amanece :parameters () :precondition (and (luz) (not (dia)))
    :effect (and (dia) (increase (nivel) 2)))"""


def random_clock_problem(
    seed: int, constraints: bool = True, til_event: bool = False
) -> tuple[str, str]:
    """Un dominio con un proceso que llena mientras está abierto, un evento que lo cierra al
    rebosar, tres acciones y una durativa, y dos tareas compuestas (``A`` usa ``B``). Las redes
    llevan restricciones de tiempo, tareas inmediatas, inlines que esperan y bloques ``[ ]``; ``A``
    puede guardar su inicio en ``(m)`` y ``calentar`` guarda su fin en ``(n)``. El estado inicial
    puede tener un literal temporizado. El ritmo es 1 y los umbrales enteros, para que la rejilla
    de 1 del oráculo no cruce un umbral que el tiempo exacto no cruza.

    Sin ``constraints``, sin las restricciones de tiempo: sin ellas, la búsqueda espera de otra
    forma (ver :meth:`DiscreteHTNTask._watched_conditions`). Con ``til_event``, el literal
    temporizado de la luz dispara además un evento que sube el nivel (:data:`DAWN`): el mundo
    mira un hecho temporizado, y lo que da un evento cuenta para la relajación."""
    r = random.Random(seed)
    b_methods = " ".join(
        f"(:method b{k} :precondition () :tasks {_network_b(r, constraints)})"
        for k in range(r.choice([1, 2]))
    )
    a_methods = " ".join(
        f"(:method a{k} :precondition () :tasks {_network_a(r, constraints)})"
        for k in range(r.choice([1, 2]))
    )
    tasks = f"(:task A :parameters () {a_methods}) (:task B :parameters () {b_methods})"
    domain = (
        DOMAIN.replace("LIMIT", str(r.choice([6, 8, 10])))
        .replace("DURATION", str(r.choice([2, 3, 5])))
        .replace("TASKS", tasks)
    )
    if til_event:
        domain = domain.replace("(luz))", "(luz) (dia))").replace(
            "  (:action abrir", f"  {DAWN}\n  (:action abrir"
        )
    goal = [_call(r, "A", True, constraints=constraints)]
    if r.random() < 0.5:
        name = r.choice(["servir", "B"])
        goal.append(_call(r, name, name == "B", constraints=constraints))
    if r.random() < 0.3:
        goal.insert(
            0, r.choice(["(:inline (luz) ())", f"(:inline (>= (nivel) {r.randint(1, 4)}) ())"])
        )
    til = f"(at {r.randint(1, 8)} (luz))" if r.random() < 0.6 else ""
    problem = (
        "(define (problem p) (:domain reloj)"
        f" (:init (= (nivel) 0) (= (m) 0) (= (n) 0) {til})"
        f" (:tasks-goal :tasks ({' '.join(goal)})))"
    )
    return domain, problem


def _network_b(r: random.Random, constraints: bool) -> str:
    names = r.sample(PRIMITIVES, r.choice([1, 2]))
    return "(" + " ".join(_call(r, name, False, constraints=constraints) for name in names) + ")"


def _network_a(r: random.Random, constraints: bool) -> str:
    pool: list[str] = r.sample(PRIMITIVES, r.choice([1, 2, 3]))
    if r.random() < 0.7:
        pool.append("B")
    if r.random() < 0.6:
        pool.append("wait")
    r.shuffle(pool)
    if r.random() < 0.4:
        pool.insert(r.randrange(len(pool)), "store")
    items: list[str] = []
    stored = False
    previous = ""  # el elemento anterior, si es una tarea sin restricciones
    k = 0
    while k < len(pool):
        name = pool[k]
        if name == "store":
            items.append("(:inline () (assign (m) ?start))")
            stored, previous = True, ""
        elif name == "wait":
            limit = r.randint(1, 9)
            items.append(r.choice(["(:inline (luz) ())", f"(:inline (>= (nivel) {limit}) ())"]))
            previous = ""
        elif (
            name in PRIMITIVES
            and k + 1 < len(pool)
            and pool[k + 1] in PRIMITIVES
            and r.random() < 0.2
        ):
            items.append(f"[ ({name}) ({pool[k + 1]}) ]")
            previous = ""
            k += 1
        elif previous and r.random() < 0.25:
            items.append(f"(! ({name}))")
            previous = name
        else:
            call = _call(r, name, name == "B", stored, constraints)
            items.append(call)
            previous = name if call == f"({name})" else ""
        k += 1
    return "(" + " ".join(items) + ")"


def _call(
    r: random.Random, name: str, compound: bool, stored: bool = False, constraints: bool = True
) -> str:
    """La llamada a una tarea con restricciones de tiempo al azar o, sin ``constraints``, sin
    ellas (los números al azar se sacan igual)."""
    call = _constrained(r, name, compound, stored)
    return call if constraints else f"({name})"


def _constrained(r: random.Random, name: str, compound: bool, stored: bool) -> str:
    constraints = []
    for _ in range(r.choice([0, 0, 1, 1, 2])):
        options = ["start>=", "start<=", "end<=", "end>="]
        if compound:
            options += ["duration>=", "duration<="]
        choice = r.choice(options)
        variable, op = choice[:-2], choice[-2:]
        value = str(r.randint(0, 8) if variable == "duration" else r.randint(0, 14))
        if variable != "duration":
            if stored and r.random() < 0.5:
                value = f"(+ (m) {r.randint(0, 6)})"
            elif not compound and r.random() < 0.2:
                value = f"(+ (n) {r.randint(0, 4)})"
        if r.random() < 0.15:
            op = op[0]  # estricta
        constraints.append(f"({op} ?{variable} {value})")
    if not constraints:
        return f"({name})"
    head = constraints[0] if len(constraints) == 1 else f"(and {' '.join(constraints)})"
    return f"({head} ({name}))"


# --- Oráculo -------------------------------------------------------------------------------------


def grid_plan(
    task: DiscreteHTNTask, step: float, horizon: float, limit: int = 200_000
) -> tuple[DiscreteHTNTask, tuple[int, ...]] | None:
    """Un plan de la tarea con las esperas en una rejilla de ``step`` hasta ``horizon`` (y la
    tarea con esa espera, para escribirlo), o ``None`` si no lo hay. Busca en anchura todos los
    estados (como mucho ``limit``)."""
    grid = replace(task, delta=step)
    wait = next(a for a in grid.actions if a.name == WAIT)
    init = grid.init
    assert isinstance(init, HTNState)
    parents: dict[HTNState, tuple[HTNState, int] | None] = {init: None}
    frontier: deque[tuple[HTNState, float]] = deque([(init, 0.0)])
    while frontier:
        state, time = frontier.popleft()
        if grid.is_goal(state):
            plan: list[int] = []
            link = parents[state]
            while link is not None:
                state, index = link
                plan.append(index)
                link = parents[state]
            return grid, tuple(reversed(plan))
        steps = [a for a in grid.applicable(state) if a.name not in (WAIT, WAIT_UNTIL)]
        immediate = any(leaf.immediate for _, leaf in eligible(state.network))
        if state.network != EMPTY and not immediate and time + step <= horizon + TOLERANCE:
            steps.append(wait)
        for action in steps:
            found, _, elapsed = grid.timed_transition(state, action)
            if found is None or found in parents:
                continue
            parents[found] = (state, action.index)
            frontier.append((found, time + elapsed))
        if len(parents) > limit:
            raise RuntimeError(f"el oráculo pasa de {limit} estados")
    return None


# --- Comprobador ---------------------------------------------------------------------------------

Edge = tuple[str, str, float]  # (u, v, w): v - u <= w


def check_times(domain: Domain, problem: Problem, plan: Plan, written: bool = False) -> str | None:
    """``None`` si hay unos instantes para los métodos y los fines de las tareas compuestas con
    los que el plan cumple la red (ver el módulo); si no, por qué. Con ``written``, los instantes
    no se buscan: son los que escribe el plan (``Plan.instants``), y tienen que cumplirla."""
    tree = plan.decomposition
    assert tree is not None and problem.tasks_goal is not None
    steps = dict(zip(tree.actions, plan.steps, strict=True))
    nodes = {node.ident: node for node in tree.tasks}
    methods = {
        (task.name.lower(), method.name.lower()): method.network
        for task in domain.tasks
        for method in task.methods
    }
    heats = sorted(
        (s.time or 0.0, (s.time or 0.0) + (s.duration or 0.0))
        for s in plan.steps
        if s.name.lower() == "calentar"
    )
    edges: list[Edge] = []
    stored = {"m": ("Z", 0.0)}  # (m): un punto y un desplazamiento (al principio, 0)
    counter = [0]
    #: Las inlines: su punto, la tarea en cuya red están (``None``: la red objetivo) y su
    #: posición entre las de esa red; y cuántas lleva cada red (por el punto de su método).
    inline_points: list[tuple[str, int | None, int]] = []
    inlines_in: dict[str, int] = {}

    def at_least(v: str, u: str, w: float) -> None:  # v - u >= w
        edges.append((v, u, -w))

    def at_most(v: str, u: str, w: float) -> None:  # v - u <= w
        edges.append((u, v, w))

    def name_of(ident: int) -> str:
        return (nodes[ident].name if ident in nodes else steps[ident].name).lower()

    def place(
        network: Network, children: dict[str, int], method: str, end: str | None
    ) -> tuple[list[str], list[str]]:
        """Los inicios de lo primero y los fines de lo último de ``network``."""
        if isinstance(network, TaskCall):
            ident = children.pop(network.name.lower())
            start, finish = f"S{ident}", f"E{ident}"
            at_least(start, method, 0.0)
            if end is not None:
                at_most(finish, end, 0.0)
            if ident in nodes:
                node = nodes[ident]
                at_least(finish, start, 0.0)
                inner = {name_of(i): i for i in node.subtasks}
                if len(inner) != len(node.subtasks):
                    raise ValueError("nombres repetidos en una red")
                place(methods[(node.name.lower(), node.method.lower())], inner, start, finish)
                if inner:
                    raise ValueError(f"tareas de más en {node.name}: {sorted(inner)}")
            else:
                written = steps[ident]
                time = written.time or 0.0
                finished = time + (written.duration or 0.0)
                at_least(start, "Z", time)
                at_most(start, "Z", time)
                at_least(finish, "Z", finished)
                at_most(finish, "Z", finished)
            for constraint in network.constraints:
                constrain(constraint, start, finish, ident in nodes)
            return [start], [finish]
        if isinstance(network, Inline):
            counter[0] += 1
            point = f"I{counter[0]}"
            k = inlines_in.get(method, 0)
            inlines_in[method] = k + 1
            inline_points.append((point, None if method == "Z" else int(method[1:]), k))
            at_least(point, method, 0.0)
            if end is not None:
                at_most(point, end, 0.0)
            effect = network.effect
            if isinstance(effect, NumericEffect) and effect.fluent.function == "m":
                stored["m"] = (method, 0.0)
            return [point], [point]
        if isinstance(network, Parallel):
            firsts: list[str] = []
            lasts: list[str] = []
            for child in network.children:
                f, la = place(child, children, method, end)
                firsts += f
                lasts += la
            return firsts, lasts
        assert isinstance(network, Sequence)
        firsts, lasts = [], []
        for child in network.children:
            f, la = place(child, children, method, end)
            if not f:
                continue
            for e in lasts:
                for s in f:
                    at_least(s, e, 0.0)
            if _immediate(child) and lasts:  # si no, lo anterior está fuera (en la red de arriba)
                (previous,) = lasts
                at_most(f[0], previous, EPSILON)
            firsts = firsts or f
            lasts = la
        return firsts, lasts

    def constrain(constraint: TimeConstraint, start: str, finish: str, compound: bool) -> None:
        point, offset = value_of(constraint.value, start)
        op = constraint.comparator
        if constraint.variable == "duration":
            bound = offset
            pairs = [(finish, start, bound)]
        else:
            target = start if constraint.variable == "start" else finish
            pairs = [(target, point, offset)]
        for v, u, w in pairs:
            if op in (">=", ">", "="):
                at_least(v, u, w + (EPSILON if op == ">" else 0.0))
            if op in ("<=", "<", "="):
                at_most(v, u, w - (EPSILON if op == "<" else 0.0))

    def value_of(expression: object, start: str) -> tuple[str, float]:
        if isinstance(expression, Number):
            return "Z", float(expression.value)
        if isinstance(expression, FluentTerm):
            if expression.function == "m":
                return stored["m"]
            assert expression.function == "n"
            time = at_time(start)
            before = [e for s, e in heats if s < time - TOLERANCE]
            return "Z", before[-1] if before else 0.0
        assert isinstance(expression, Arithmetic) and expression.op == "+"
        point, offset = value_of(expression.args[0], start)
        _, extra = value_of(expression.args[1], start)
        return point, offset + extra

    def at_time(start: str) -> float:
        ident = int(start[1:])
        return steps[ident].time or 0.0  # (n) solo en tareas primitivas

    root = {name_of(i): i for i in tree.root}
    try:
        place(problem.tasks_goal, root, "Z", None)
    except (KeyError, ValueError) as error:
        return f"la descomposición no sigue la red: {error}"
    if root:
        return f"tareas de más en la red objetivo: {sorted(root)}"
    if written:
        instants = plan.instants
        assert instants is not None, "el plan no escribe sus instantes"

        def pin(point: str, value: float) -> None:
            at_least(point, "Z", value - TOLERANCE)
            at_most(point, "Z", value + TOLERANCE)

        for ident in nodes:
            pin(f"S{ident}", instants.methods[ident])
            pin(f"E{ident}", instants.ends[ident])
        where = {(i.parent, i.position): instants.inlines[i.ident] for i in tree.inlines}
        for point, parent, k in inline_points:
            if (parent, k) not in where:
                return f"el plan no da el instante de la inline {k} de {parent or 'root'}"
            pin(point, where[parent, k])
        if len(where) != len(inline_points):
            return "el plan da instantes de inlines que no están en la red"
    return _inconsistent(edges)


def _immediate(network: Network) -> bool:
    """Si ``network`` empieza con una tarea inmediata."""
    if isinstance(network, TaskCall):
        return network.immediate
    if isinstance(network, Sequence) and network.children:
        return _immediate(network.children[0])
    return False


def _inconsistent(edges: list[Edge]) -> str | None:
    """Bellman-Ford desde un origen unido a todo: ``None`` si no hay un ciclo negativo."""
    nodes = {u for u, _, _ in edges} | {v for _, v, _ in edges}
    distance = dict.fromkeys(nodes, 0.0)
    for _ in range(len(nodes)):
        changed = False
        for u, v, w in edges:
            if distance[u] + w < distance[v] - TOLERANCE:
                distance[v] = distance[u] + w
                changed = True
        if not changed:
            return None
    return "las restricciones de tiempo no se cumplen"
