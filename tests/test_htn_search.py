"""Búsqueda jerárquica por progresión: la red pendiente, los pasos y el motor."""

import pytest

from pyplanner.grounding.htn import (
    EMPTY,
    GroundInlineLeaf,
    GroundPermutation,
    GroundSequence,
    GroundTaskLeaf,
    ground_htn,
    leaves,
    permutation,
    sequence,
)
from pyplanner.grounding.htn_task import HTNState, HTNTask, eligible, replace_at
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.search.config import SearchConfig
from pyplanner.search.engine import search
from tests.test_htn_grounding import load


def leaf(name: str, immediate: bool = False) -> GroundTaskLeaf:
    return GroundTaskLeaf((name, ()), immediate)


A, B, C, D = leaf("a"), leaf("b"), leaf("c"), leaf("d")


def names(network: object) -> list[str]:
    return [found.key[0] for _, found in eligible(network)]  # type: ignore[arg-type, union-attr]


def test_eligible_tasks() -> None:
    assert names(EMPTY) == []
    assert names(sequence([A, B])) == ["a"]
    assert names(permutation([sequence([A, B]), sequence([C, D])])) == ["a", "c"]
    # Una tarea inmediata elegible es el único paso posible.
    # En el bloque, las hojas van antes que las secuencias (su orden canónico).
    assert names(permutation([sequence([A, leaf("b", True)]), C])) == ["c", "a"]
    assert names(permutation([leaf("b", True), C])) == ["b"]


def test_replace_at_normalizes() -> None:
    network = permutation([sequence([A, B]), sequence([C, D])])
    (path_a, _), (path_c, _) = eligible(network)
    assert replace_at(network, path_a, EMPTY) == permutation([B, sequence([C, D])])
    assert replace_at(network, path_c, sequence([D, D])) == permutation(
        [sequence([A, B]), sequence([D, D, D])]
    )
    assert replace_at(sequence([A, B]), (0,), EMPTY) == B
    assert replace_at(A, (), EMPTY) == EMPTY


def test_states_survive_pickle(task: HTNTask) -> None:
    import pickle

    state = HTNState(5, (1.0,), permutation([A, sequence([B, C])]))
    copy = pickle.loads(pickle.dumps(state))
    assert copy == state and copy.network == state.network and hash(copy) == hash(state)
    restored = pickle.loads(pickle.dumps(task))
    assert restored.init == task.init and restored.instances == task.instances


def test_states_compare_by_network() -> None:
    one = HTNState(1, (), A)
    assert one == HTNState(1, (), A)
    assert hash(one) == hash(HTNState(1, (), A))
    assert one != HTNState(1, (), B)
    assert len({one, HTNState(1, (), A), HTNState(1, (), B)}) == 2


@pytest.fixture(scope="module")
def task() -> HTNTask:
    return HTNTask.from_grounding(ground_htn(*load()))


def test_initial_state_and_goal(task: HTNTask) -> None:
    init = task.init
    assert isinstance(init, HTNState)
    assert init.network == GroundTaskLeaf(("@root", ()))
    assert not task.is_goal(init)
    assert task.is_goal(HTNState(init.facts, init.values, EMPTY))
    assert task.path_independent


def test_steps_follow_the_network(task: HTNTask) -> None:
    init = task.init
    (root,) = task.applicable(init)
    assert task.action_at(root.index) is root and not task.is_step(root)
    state, cost = task.transition(init, root)
    assert cost == 0 and isinstance(state, HTNState)
    assert state.network == GroundTaskLeaf(("todo", ("v1", "v1")))
    # todo tiene dos métodos aplicables, en el orden en que están escritos.
    methods = list(task.applicable(state))
    assert [task.instances[m.index].name for m in methods] == ["ambas", "marcar"]
    ambas, _ = task.transition(state, methods[0])
    assert isinstance(ambas, HTNState)
    assert isinstance(ambas.network, GroundPermutation)


def test_same_action_in_two_tasks_gives_two_steps() -> None:
    domain_text = """
    (define (domain Doble)
      (:requirements :typing :htn-expansion)
      (:constants A B C - object)
      (:predicates (hecho ?x - object))
      (:action poner :parameters (?x - object) :precondition () :effect (hecho ?x))
      (:task dos :parameters ()
        (:method m :tasks < ((poner A) (poner B)) ((poner A) (poner C)) >)))
    """
    problem_text = """
    (define (problem Uno) (:domain Doble)
      (:init) (:tasks-goal :tasks ((dos))))
    """
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    (root,) = task.applicable(task.init)
    decomposed = task.apply(task.init, root)
    assert decomposed is not None
    (method,) = task.applicable(decomposed)
    state = task.apply(decomposed, method)
    assert state is not None
    first, second = task.applicable(state)
    size = len(task.actions)
    assert second.index == first.index + size
    assert task.action_at(second.index).index == second.index
    assert task.action_at(second.index).name == first.name == "poner"
    after_first = task.apply(state, first)
    after_second = task.apply(state, task.action_at(second.index))
    assert after_first is not None and after_second is not None
    assert after_first != after_second
    assert after_first.facts == after_second.facts


@pytest.mark.parametrize(
    "config",
    [
        SearchConfig("astar-blind", "astar", "blind"),
        SearchConfig("gbfs-goalcount", "gbfs", "goalcount"),
        SearchConfig("lazy-goalcount", "gbfs", "goalcount", lazy=True),
    ],
    ids=lambda config: config.name,
)
def test_engine_finds_a_plan(task: HTNTask, config: SearchConfig) -> None:
    result = search(task, config)
    assert result.solved and result.plan is not None
    steps = [task.action_at(i) for i in result.plan]
    plan = [(a.name, a.args) for a in steps if task.is_step(a)]
    assert plan == [("montar", ("v1", "a")), ("montar", ("v1", "a"))]
    assert result.cost == 2
    # Repetir los pasos lleva a la red vacía.
    state = task.init
    for step in steps:
        successor = task.apply(state, step)
        assert successor is not None
        state = successor
    assert task.is_goal(state)


def test_unsolvable_when_no_method_applies() -> None:
    from dataclasses import replace

    domain, problem = load()
    # Sin V1 en ningún sitio no se puede colocar.
    init = frozenset(atom for atom in problem.init if atom.predicate != "en")
    task = HTNTask.from_grounding(ground_htn(domain, replace(problem, init=init)))
    result = search(task, SearchConfig("gbfs-goalcount", "gbfs", "goalcount"))
    assert not result.solved


def test_networks_after_decomposition_are_normalized(task: HTNTask) -> None:
    state = task.init
    seen = 0
    frontier = [state]
    while frontier and seen < 200:
        current = frontier.pop()
        assert isinstance(current, HTNState)
        for step in task.applicable(current):
            successor, _ = task.transition(current, step)
            assert isinstance(successor, HTNState)
            network = successor.network
            if isinstance(network, GroundSequence):
                assert len(network.children) != 1
                assert not any(isinstance(c, GroundSequence) for c in network.children)
            frontier.append(successor)
            seen += 1


# --- La composición relajada y las heurísticas ------------------------------------------------


def test_composition_structure(task: HTNTask) -> None:
    composition = task.composition
    relaxed = composition.task
    assert len(relaxed.actions) == len(task.actions)
    extra = len(relaxed.facts) - len(task.facts)
    keys = len(composition.ok_task) + len(composition.ok_inline)
    assert extra == 2 * keys
    lejos = next(i for i, m in task.instances.items() if m.name == "lejos")
    method = relaxed.actions[lejos]
    names = {relaxed.facts[f].predicate for f in method.pre_facts}
    assert {"@done@llevar", "@done@montar"} <= names
    assert {relaxed.facts[f].predicate for f in method.add_facts} == {
        "@done@colocar",
        "@ok@colocar",
    }
    assert method.cost == 1 and task.actions[lejos].cost == 0
    assert composition.admissible.actions[lejos].cost == 0
    (clause,) = relaxed.goal
    assert clause.pos & composition.all_ok == composition.all_ok


def test_relaxed_state_frees_the_tasks_not_pending(task: HTNTask) -> None:
    composition = task.composition
    init = task.init
    relaxed = composition.relaxed(init)
    root = composition.ok_task[("@root", ())]
    assert not relaxed.facts >> root & 1
    assert relaxed.facts & composition.all_ok == composition.all_ok & ~(1 << root)
    done = HTNState(init.facts, init.values, EMPTY)
    assert composition.relaxed(done).facts & composition.all_ok == composition.all_ok


@pytest.mark.parametrize("name", ["goalcount", "hadd", "ff", "hmax"])
def test_heuristics_on_the_composition(task: HTNTask, name: str) -> None:
    from pyplanner.heuristics import create_heuristic

    heuristic = create_heuristic(name, task, "python")
    init = task.init
    assert isinstance(init, HTNState)
    goal = HTNState(init.facts, init.values, EMPTY)
    start, end = heuristic.evaluate_batch([init, goal])
    assert end.value == 0
    assert 0 < start.value < float("inf")
    if name == "goalcount":
        assert start.value == 1  # solo la raíz pendiente
    if name == "hmax":
        assert start.value <= 2  # admisible: el plan óptimo cuesta 2


def test_unrealizable_tasks_are_dead_ends() -> None:
    from dataclasses import replace

    from pyplanner.heuristics import create_heuristic

    domain, problem = load()
    init = frozenset(atom for atom in problem.init if atom.predicate != "en")
    task = HTNTask.from_grounding(ground_htn(domain, replace(problem, init=init)))
    assert create_heuristic("hadd", task, "python").evaluate(task.init).is_dead_end


@pytest.mark.parametrize(
    "config",
    [
        SearchConfig("gbfs-ff", "gbfs", "ff", preferred_operators=True),
        SearchConfig("lazy-ff", "gbfs", "ff", preferred_operators=True, lazy=True),
        SearchConfig("gbfs-hadd", "gbfs", "hadd"),
        SearchConfig("astar-hmax", "astar", "hmax"),
    ],
    ids=lambda config: config.name,
)
def test_engine_with_the_composition(task: HTNTask, config: SearchConfig) -> None:
    result = search(task, config)
    assert result.solved and result.cost == 2


def test_unit_costs_keep_methods_free(task: HTNTask) -> None:
    unit = task.with_unit_costs()
    assert isinstance(unit, HTNTask)
    for action in unit.actions:
        assert action.cost == (1.0 if unit.is_step(action) else 0.0)


# --- :maintain ----------------------------------------------------------------------------

GRUA = """
(define (domain Grua)
  (:requirements :typing :negative-preconditions :htn-expansion)
  (:types maquina)
  (:predicates (cargada ?m - maquina) (vacia ?m - maquina))
  (:action cargar :parameters (?m - maquina) :precondition () :effect (:maintain (cargada ?m)))
  (:action vaciar
    :parameters (?m - maquina) :precondition ()
    :effect (and (not (cargada ?m)) (vacia ?m)))
  (:action soltar
    :parameters (?m - maquina) :precondition ()
    :effect (not (:maintain (cargada ?m))))
  (:action descargar
    :parameters (?m - maquina) :precondition ()
    :effect (and (not (:maintain (cargada ?m))) (not (cargada ?m))))
  (:task Antes :parameters (?m - maquina)
    (:method m :tasks ((cargar ?m) (vaciar ?m) (soltar ?m))))
  (:task Despues :parameters (?m - maquina)
    (:method m :tasks ((cargar ?m) (soltar ?m) (vaciar ?m))))
  (:task Cualquiera :parameters (?m - maquina)
    (:method antes :tasks ((Antes ?m)))
    (:method despues :tasks ((Despues ?m))))
  (:task Junta :parameters (?m - maquina)
    (:method m :tasks ((cargar ?m) (descargar ?m))))
)
"""


def grua(task: str) -> HTNTask:
    problem = f"""
    (define (problem Uno) (:domain Grua)
      (:objects M1 - maquina) (:init) (:tasks-goal :tasks (({task} M1))))
    """
    domain = load_domain(parse_hpdl(GRUA))
    return HTNTask.from_grounding(ground_htn(domain, load_problem(parse_hpdl(problem), domain)))


def plan_of(task: HTNTask) -> list[str] | None:
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    if result.plan is None:
        return None
    return [a.name for a in (task.action_at(i) for i in result.plan) if task.is_step(a)]


def test_maintain_protects_until_released() -> None:
    # Vaciar borraría la carga, que está protegida hasta soltarla.
    assert plan_of(grua("Antes")) is None
    assert plan_of(grua("Despues")) == ["cargar", "soltar", "vaciar"]
    assert plan_of(grua("Cualquiera")) == ["cargar", "soltar", "vaciar"]


def test_maintain_can_be_released_and_deleted_at_once() -> None:
    assert plan_of(grua("Junta")) == ["cargar", "descargar"]


def test_maintain_grounding() -> None:
    task = grua("Cualquiera")
    vaciar = next(a for a in task.actions if a.name == "vaciar")
    names = {task.facts[f].predicate for f in vaciar.neg_facts}
    assert names == {"@protected@cargada"}
    cargar = next(a for a in task.actions if a.name == "cargar")
    added = {task.facts[f].predicate for f in cargar.add_facts}
    assert added == {"cargada", "@protected@cargada"}


# --- Corte de métodos y :random -----------------------------------------------------------

CORTE = """
(define (domain Corte)
  (:requirements :typing :htn-expansion)
  (:types obj)
  (:constants X1 X2 - obj)
  (:predicates (p ?x - obj) (bueno ?x - obj) (usado ?x - obj) (otro-hecho))
  (:action usar :parameters (?x - obj) :precondition (bueno ?x) :effect (usado ?x))
  (:action otro :parameters () :precondition () :effect (otro-hecho))
  (:task CON :parameters ()
    (! (:method m1 :precondition (p ?x) :tasks ((usar ?x)))
       (:method m2 :precondition () :tasks ((otro)))))
  (:task SIN :parameters ()
    (:method m1 :precondition (p ?x) :tasks ((usar ?x)))
    (:method m2 :precondition () :tasks ((otro))))
  (:task AZAR :parameters ()
    (! :random
       (:method m1 :precondition () :tasks ((usar X1)))
       (:method m2 :precondition () :tasks ((otro)))
       (:method m3 :precondition () :tasks ((usar X2))))))
"""


def corte(init: str, task: str, domain: str = CORTE) -> HTNTask:
    problem = f"""
    (define (problem Uno) (:domain Corte)
      (:init (p X1) (p X2) {init}) (:tasks-goal :tasks (({task}))))
    """
    loaded = load_domain(parse_hpdl(domain))
    return HTNTask.from_grounding(ground_htn(loaded, load_problem(parse_hpdl(problem), loaded)))


@pytest.mark.parametrize(
    ("init", "task", "plan"),
    [
        # Como SIADEX (caso c11): m1 se cumple y descarta m2, con todas sus ligaduras.
        ("(bueno X2)", "CON", ["usar"]),
        ("(bueno X1)", "CON", ["usar"]),
        # m1 se cumple, pero ninguna de sus ligaduras sirve: m2 ya está descartado.
        ("", "CON", None),
        # Sin corte, m2 sigue disponible.
        ("", "SIN", ["otro"]),
    ],
)
def test_method_cut(init: str, task: str, plan: list[str] | None) -> None:
    assert plan_of(corte(init, task)) == plan


def test_random_methods_are_shuffled_reproducibly() -> None:
    first = corte("(bueno X1) (bueno X2)", "AZAR")
    order = [first.instances[i].name for i in first.methods[("azar", ())]]
    assert sorted(order) == ["m1", "m2", "m3"]
    again = corte("(bueno X1) (bueno X2)", "AZAR")
    assert [again.instances[i].name for i in again.methods[("azar", ())]] == order
    # Con corte, gana el primero del orden barajado.
    expected = {"m1": ["usar"], "m2": ["otro"], "m3": ["usar"]}[order[0]]
    assert plan_of(first) == expected


# --- El corte en las fórmulas y :sortby ----------------------------------------------------------


def hpdl_task(domain_text: str, problem_text: str) -> HTNTask:
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    return HTNTask.from_grounding(ground_htn(domain, problem))


def steps_of(task: HTNTask) -> list[str] | None:
    """Las acciones del plan, con sus argumentos (``None`` si no hay plan)."""
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    if result.plan is None:
        return None
    actions = (task.action_at(i) for i in result.plan)
    return [" ".join((a.name, *a.args)) for a in actions if task.is_step(a)]


CORTE_FORMULA = """
(define (domain CorteFormula)
  (:requirements :typing :htn-expansion)
  (:types obj val)
  (:constants a b - obj y1 y2 - val)
  (:predicates (p ?x - obj) (q ?y - val) (pp ?x - obj ?y - val) (r ?x - obj) (ok ?x - obj)
               (hecho ?x - obj) (marca ?x - obj))
  (:action usar :parameters (?x - obj) :precondition (ok ?x) :effect (hecho ?x))
  (:action otro :parameters () :precondition () :effect ())
  (:action fin :parameters () :precondition (marca b) :effect ())
  (:action revisar :parameters () :precondition (and (! (p ?x - obj)) (r ?x)) :effect ())
  (:action ver :parameters () :precondition (and (p ?x - obj) (r ?x)) :effect ())
  (:task T1 :parameters () (:method m :precondition (! (p ?x)) :tasks ((usar ?x))))
  (:task T2 :parameters ()
    (:method m :precondition (and (q ?y) (! (pp ?x ?y))) :tasks ((usar ?x))))
  (:task T3 :parameters () (:method m :precondition (and (! (p ?x)) (r ?x)) :tasks ((usar ?x))))
  (:task T4 :parameters () (:method m :precondition (p ?x) :tasks ((usar ?x))))
  (:task T5 :parameters ()
    (:method m :precondition (and (! (p ?x)) (r ?x)) :tasks ((usar ?x)))
    (:method n :precondition () :tasks ((otro))))
  (:task T6 :parameters ()
    (! (:method m :precondition (! (p ?x)) :tasks ((usar ?x)))
       (:method n :precondition () :tasks ((otro)))))
  (:task T7 :parameters ()
    (:method m :precondition () :tasks ((:inline (! (p ?x)) (marca ?x)) (usar ?x))))
  (:task T8 :parameters ()
    (:method m :precondition () :tasks ((:inline (p ?x) (marca ?x)) (usar ?x))))
  (:task T9 :parameters ()
    (:method m :precondition () :tasks ((:!inline (and (! (p ?x)) (r ?x)) (marca ?x)) (fin))))
  (:task T10 :parameters ()
    (:method m :precondition () :tasks ((:!inline (and (p ?x) (r ?x)) (marca ?x)) (fin))))
)
"""


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # Como SIADEX (caso c31): el corte se queda con la primera ligadura, (p a), aunque
        # después falle la subtarea (T1) o un literal posterior (T3).
        ("(T1)", None),
        # Lo ligado antes del corte sigue siendo una alternativa.
        ("(T2)", ["usar b"]),
        ("(T3)", None),
        ("(T4)", ["usar b"]),
        # Si la precondición falla así, se prueba el método siguiente...
        ("(T5)", ["otro"]),
        # ...salvo con corte de métodos: el primero se cumple y descarta el segundo.
        ("(T6)", None),
        # En una inline, el corte se queda con la primera ligadura de lo que liga ella.
        ("(T7)", None),
        ("(T8)", ["usar b"]),
        # Una :!inline cuya condición no da ninguna ligadura no hace nada.
        ("(T9)", None),
        ("(T10)", ["fin"]),
        # En una acción: con el corte, (r a) falla y no hay otra ligadura.
        ("(revisar)", None),
        ("(ver)", ["ver"]),
    ],
)
def test_cut_in_formulas(tasks: str, plan: list[str] | None) -> None:
    problem = f"""
    (define (problem Uno) (:domain CorteFormula)
      (:init (p a) (p b) (q y1) (q y2) (pp a y1) (pp b y2) (r b) (ok b))
      (:tasks-goal :tasks ({tasks})))
    """
    assert steps_of(hpdl_task(CORTE_FORMULA, problem)) == plan


ORDEN = """
(define (domain Orden)
  (:requirements :typing :htn-expansion :fluents)
  (:types obj)
  (:constants a b c d - obj)
  (:predicates (p ?x - obj) (anotado ?x - obj) (q ?x - obj ?y - obj))
  (:functions (valor ?x - obj) (peso ?x - obj))
  (:action anotar :parameters (?x - obj) :precondition () :effect (anotado ?x))
  (:action anotar2 :parameters (?x ?y - obj) :precondition () :effect (anotado ?y))
  (:action poner :parameters (?x - obj) :precondition () :effect (p ?x))
  (:action quitar :parameters (?x - obj) :precondition () :effect (not (p ?x)))
  (:action poner-ba :parameters () :precondition () :effect (and (p b) (p a)))
  (:action poner-ab :parameters () :precondition () :effect (and (p a) (p b)))
  (:task Primero :parameters () (:method m :precondition (! (p ?x)) :tasks ((anotar ?x))))
  (:task Mayor :parameters () (:method m
    :precondition (! (:sortby ?v :desc (and (p ?x) (bind ?v (valor ?x)))))
    :tasks ((anotar ?x))))
  (:task Menor :parameters () (:method m
    :precondition (! (:sortby ?v :asc (and (p ?x) (bind ?v (valor ?x)))))
    :tasks ((anotar ?x))))
  (:task Ultimo :parameters () (:method m
    :precondition (! (:sortby ?x :desc (p ?x)))
    :tasks ((anotar ?x))))
  (:task Dos :parameters () (:method m
    :precondition (! (:sortby ?v :asc ?w :desc
                       (and (p ?x) (bind ?v (valor ?x)) (bind ?w (peso ?x)))))
    :tasks ((anotar ?x))))
  (:task Pares :parameters () (:method m
    :precondition (! (:sortby ?x :asc (q ?x ?y)))
    :tasks ((anotar2 ?x ?y))))
  (:task Todos :parameters () (:method m
    :precondition (:sortby ?v :desc (and (p ?x) (bind ?v (valor ?x))))
    :tasks ((anotar ?x))))
)
"""


def orden(init: str, tasks: str) -> HTNTask:
    problem = f"""
    (define (problem Uno) (:domain Orden) (:init {init}) (:tasks-goal :tasks ({tasks})))
    """
    return hpdl_task(ORDEN, problem)


VALUES = "(= (valor a) 1) (= (valor b) 5) (= (valor c) 5) (= (valor d) 2)"


@pytest.mark.parametrize(
    ("init", "tasks", "plan"),
    [
        # El orden de :init y, después, el orden en que cada hecho se hizo cierto por última
        # vez (como SIADEX en el caso c30).
        ("(p b)", "(poner a) (Primero)", ["poner a", "anotar b"]),
        ("(p b) (p c)", "(poner a) (Primero)", ["poner a", "anotar b"]),
        ("(p a) (p b)", "(quitar a) (poner a) (Primero)", ["quitar a", "poner a", "anotar b"]),
        ("", "(poner c) (poner a) (Primero)", ["poner c", "poner a", "anotar c"]),
        # Añadir un hecho que ya era cierto lo pasa al final.
        ("(p a) (p b)", "(poner a) (Primero)", ["poner a", "anotar b"]),
        # Los que añade una acción, en el orden escrito de su efecto.
        ("", "(poner-ba) (Primero)", ["poner-ba", "anotar b"]),
        ("", "(poner-ab) (Primero)", ["poner-ab", "anotar a"]),
        # :sortby, con los empates en el orden del estado.
        (f"(p c) (p a) (p d) (p b) {VALUES}", "(Mayor)", ["anotar c"]),
        (f"(p b) (p d) (p a) (p c) {VALUES}", "(Mayor)", ["anotar b"]),
        (f"(p c) (p a) (p d) (p b) {VALUES}", "(Menor)", ["anotar a"]),
        # Los objetos, por su nombre.
        ("(p a) (p c) (p b)", "(Ultimo)", ["anotar c"]),
        ("(q b a) (q a d) (q a c) (q b b)", "(Pares)", ["anotar2 a d"]),
        # Varias claves, cada una en su sentido.
        (
            "(p c) (p a) (p d) (p b) (= (valor a) 1) (= (valor b) 1) (= (valor c) 1) "
            "(= (valor d) 2) (= (peso a) 1) (= (peso b) 3) (= (peso c) 3) (= (peso d) 9)",
            "(Dos)",
            ["anotar c"],
        ),
    ],
)
def test_binding_order(init: str, tasks: str, plan: list[str]) -> None:
    assert steps_of(orden(init, tasks)) == plan


def test_state_carries_the_order_of_facts_inside_cuts() -> None:
    task = orden("(p c) (p a) (anotado b)", "(poner b) (Primero)")
    control = task.control
    assert control is not None and control.ordered == {"p"}
    init = task.init
    assert isinstance(init, HTNState)
    assert [control.fact_of[i] for i in init.order] == [("p", ("c",)), ("p", ("a",))]
    # Mismos hechos en otro orden: otro estado.
    assert init != HTNState(init.facts, init.values, init.network, init.order[::-1])


def test_sortby_without_cut_orders_the_methods() -> None:
    task = orden(
        "(p a) (p b) (p c) (p d) (= (valor a) 1) (= (valor b) 5) (= (valor c) 3) (= (valor d) 2)",
        "(Todos)",
    )
    (root,) = task.applicable(task.init)
    state = task.apply(task.init, root)
    assert state is not None
    chosen = [dict(task.instances[a.index].binding)["?x"] for a in task.applicable(state)]
    assert chosen == ["b", "c", "d", "a"]


def test_tasks_with_search_control_survive_pickle() -> None:
    import pickle

    task = orden("(p b) (p c)", "(poner a) (Primero)")
    restored = pickle.loads(pickle.dumps(task))
    assert restored.init == task.init and steps_of(restored) == ["poner a", "anotar b"]


# --- bind de un número usado en una inline del método --------------------------------------------

CAPTURA = """
(define (domain Captura)
  (:requirements :typing :htn-expansion :fluents)
  (:predicates (alto) (bajo))
  (:functions (nivel) (guardado))
  (:action subir :parameters () :precondition () :effect (increase (nivel) 10))
  (:action fin :parameters () :precondition (bajo) :effect ())
  (:action comprobar :parameters () :precondition (= (guardado) 1) :effect ())
  (:task Medir :parameters ()
    (:method m :precondition (bind ?v (nivel))
      :tasks ((subir) (:inline (< ?v 5) (bajo)) (fin))))
  (:task Guardar :parameters ()
    (:method m :precondition (bind ?v (nivel))
      :tasks ((subir) (:inline () (assign (guardado) ?v)) (comprobar))))
  (:task Mirar :parameters ()
    (:method m :precondition (and (bind ?v (nivel)) (> ?v 0))
      :tasks ((:inline (> ?v 5) (alto)) (fin)))
    (:method n :precondition () :tasks ((subir))))
)
"""


def captura(init: str, tasks: str) -> HTNTask:
    problem = f"""
    (define (problem Uno) (:domain Captura) (:init {init}) (:tasks-goal :tasks ({tasks})))
    """
    return hpdl_task(CAPTURA, problem)


@pytest.mark.parametrize(
    ("init", "tasks", "plan"),
    [
        # El valor es el de cuando se aplica el método (1), no el de cuando llega la inline (11).
        ("(= (nivel) 1)", "(Medir)", ["subir", "fin"]),
        ("(= (nivel) 1)", "(Guardar)", ["subir", "comprobar"]),
        # Sin valor, el bind falla (como en SIADEX) y no hay método.
        ("", "(Medir)", None),
        # El método se aplica con ?v = 1, y su inline falla.
        ("(= (nivel) 1)", "(Mirar)", ["subir"]),
    ],
)
def test_bind_captured_by_the_method(init: str, tasks: str, plan: list[str] | None) -> None:
    assert steps_of(captura(init, tasks)) == plan


def test_captured_values_go_with_the_network() -> None:
    task = captura("(= (nivel) 1)", "(Medir)")
    state = task.init
    (root,) = task.applicable(state)
    opened = task.apply(state, root)
    assert isinstance(opened, HTNState)
    (method,) = task.applicable(opened)
    reduced = task.apply(opened, method)
    assert isinstance(reduced, HTNState)
    (inline,) = (leaf for leaf in leaves(reduced.network) if isinstance(leaf, GroundInlineLeaf))
    assert [value for _, value in inline.captured] == [1.0]
    # Fuera de la inline, la variable auxiliar no tiene valor: no distingue estados.
    assert all(
        state.values[i] is None
        for i, term in enumerate(task.variables)
        if term.function.startswith("@captured")
    )


# --- Variables propias, corte y :sortby en la condición de un when ------------------------------

CONDICIONALES = """
(define (domain Condicionales)
  (:requirements :typing :equality :negative-preconditions :htn-expansion :fluents
                 :conditional-effects)
  (:types obj)
  (:constants a b c d - obj)
  (:predicates (objeto ?x - obj) (p ?x - obj) (marcado ?x - obj) (r ?x - obj ?y - obj)
               (q ?x - obj) (listo))
  (:functions (valor ?x - obj) (ultimo) (cuenta))
  (:action marcar-todos :parameters () :precondition () :effect (when (p ?x) (marcado ?x)))
  (:action marcar-uno :parameters () :precondition () :effect (when (! (p ?x)) (marcado ?x)))
  (:action marcar-mayor :parameters () :precondition ()
    :effect (when (! (:sortby ?x :desc (p ?x))) (marcado ?x)))
  (:action anotar-asc :parameters () :precondition ()
    :effect (when (:sortby ?v :asc (and (p ?x) (bind ?v (valor ?x)))) (assign (ultimo) ?v)))
  (:action anotar-desc :parameters () :precondition ()
    :effect (when (:sortby ?v :desc (and (p ?x) (bind ?v (valor ?x)))) (assign (ultimo) ?v)))
  (:action anotar :parameters () :precondition ()
    :effect (when (and (p ?x) (bind ?v (valor ?x))) (assign (ultimo) ?v)))
  (:action contar :parameters () :precondition () :effect (when (p ?x) (increase (cuenta) 1)))
  (:action borrar-y-marcar :parameters () :precondition ()
    :effect (and (not (p a)) (when (p ?x) (marcado ?x))))
  (:action marcar-r :parameters () :precondition ()
    :effect (when (and (! (:sortby ?x :asc (p ?x))) (r ?x ?y)) (marcado ?y)))
  (:action marcar-de :parameters (?x - obj) :precondition ()
    :effect (when (! (:sortby ?y :desc (r ?x ?y))) (marcado ?y)))
  (:action contar-r :parameters () :precondition () :effect (when (r ?x ?y) (increase (cuenta) 1)))
  (:action encolar-asc :parameters () :precondition ()
    :effect (when (:sortby ?v :asc (and (p ?x) (bind ?v (valor ?x)))) (q ?x)))
  (:action encolar :parameters () :precondition () :effect (when (p ?x) (q ?x)))
  (:action poner-listo :parameters () :precondition () :effect (listo))
  (:action visto :parameters (?x - obj) :precondition () :effect ())
  (:action nada :parameters (?x - obj) :precondition () :effect ())
  (:action es :parameters (?x - obj) :precondition () :effect ())
  (:task Ver :parameters (?x - obj)
    (:method si :precondition (marcado ?x) :tasks ((visto ?x)))
    (:method no :precondition (not (marcado ?x)) :tasks ((nada ?x))))
  (:task Todos :parameters ()
    (:method m :precondition () :tasks ((Ver a) (Ver b) (Ver c) (Ver d))))
  (:task LeerUltimo :parameters ()
    (:method m :precondition (and (objeto ?x) (= (valor ?x) (ultimo))) :tasks ((es ?x))))
  (:task LeerCuenta :parameters ()
    (:method m :precondition (and (objeto ?x) (= (valor ?x) (cuenta))) :tasks ((es ?x))))
  (:task LeerConBind :parameters ()
    (:method m :precondition (and (bind ?v (ultimo)) (objeto ?x) (= (valor ?x) ?v))
      :tasks ((es ?x))))
  (:task PrimeroQ :parameters () (:method m :precondition (! (q ?x)) :tasks ((es ?x))))
  (:task EnInline :parameters ()
    (:method m :precondition ()
      :tasks ((:inline () (when (! (:sortby ?x :desc (p ?x))) (marcado ?x))) (Todos))))
  (:task EnInlineCorte :parameters ()
    (:method m :precondition ()
      :tasks ((:!inline (listo) (when (! (:sortby ?x :asc (p ?x))) (marcado ?x))) (Todos))))
)
"""


def condicionales(tasks: str) -> HTNTask:
    problem = f"""
    (define (problem Uno) (:domain Condicionales)
      (:init (objeto a) (objeto b) (objeto c) (objeto d) (p c) (p a) (p d) (p b)
        (r b c) (r b a) (r c d) (r a d)
        (= (valor a) 2) (= (valor b) 1) (= (valor c) 4) (= (valor d) 3)
        (= (ultimo) 0) (= (cuenta) 0))
      (:tasks-goal :tasks ({tasks})))
    """
    return hpdl_task(CONDICIONALES, problem)


def _seen(*marked: str) -> list[str]:
    return [f"{'visto' if x in marked else 'nada'} {x}" for x in "abcd"]


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # Sin control, el efecto se aplica una vez por cada ligadura de la condición.
        ("(marcar-todos) (Todos)", ["marcar-todos", *_seen("a", "b", "c", "d")]),
        # El corte se queda con la primera, en el orden de :init (SIADEX: la de su tabla hash).
        ("(marcar-uno) (Todos)", ["marcar-uno", *_seen("c")]),
        ("(marcar-mayor) (Todos)", ["marcar-mayor", *_seen("d")]),
        # De varias asignaciones vale la última: con :sortby, la de la clave mayor o menor...
        ("(anotar-asc) (LeerUltimo)", ["anotar-asc", "es c"]),
        ("(anotar-desc) (LeerUltimo)", ["anotar-desc", "es b"]),
        ("(anotar-desc) (LeerConBind)", ["anotar-desc", "es b"]),
        # ...y sin él, la última en el orden de :init.
        ("(anotar) (LeerUltimo)", ["anotar", "es b"]),
        # Los increase se suman, uno por ligadura.
        ("(contar) (LeerCuenta)", ["contar", "es c"]),
        ("(contar-r) (LeerCuenta)", ["contar-r", "es c"]),
        # La condición se evalúa antes de la acción, como en PDDL (SIADEX no marca a).
        ("(borrar-y-marcar) (Todos)", ["borrar-y-marcar", *_seen("a", "b", "c", "d")]),
        # El corte solo en una parte: la primera ?x y, con ella, todas las ?y.
        ("(marcar-r) (Todos)", ["marcar-r", *_seen("d")]),
        # Con un parámetro de la acción ligado.
        ("(marcar-de b) (Todos)", ["marcar-de b", *_seen("c")]),
        ("(marcar-de d) (Todos)", ["marcar-de d", *_seen()]),
        # En una inline, y en una :!inline, que no hace nada si su condición no se cumple.
        ("(EnInline)", _seen("d")),
        ("(EnInlineCorte)", _seen()),
        ("(poner-listo) (EnInlineCorte)", ["poner-listo", *_seen("a")]),
    ],
)
def test_search_control_in_when_conditions(tasks: str, plan: list[str]) -> None:
    assert steps_of(condicionales(tasks)) == plan


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # Los hechos que añade un when van en el orden de sus ligaduras: con :sortby, el de
        # sus claves, y sin él, el de :init (no el de los hechos).
        ("(encolar-asc) (PrimeroQ)", ["encolar-asc", "es b"]),
        ("(encolar) (PrimeroQ)", ["encolar", "es c"]),
    ],
)
def test_when_adds_facts_in_the_order_of_its_bindings(tasks: str, plan: list[str]) -> None:
    assert steps_of(condicionales(tasks)) == plan


def test_tasks_with_controlled_whens_survive_pickle() -> None:
    import pickle

    task = condicionales("(marcar-mayor) (Todos)")
    restored = pickle.loads(pickle.dumps(task))
    assert steps_of(restored) == ["marcar-mayor", *_seen("d")]
