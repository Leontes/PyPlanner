"""Búsqueda jerárquica por progresión: la red pendiente, los pasos y el motor."""

import pytest

from pyplanner.grounding.htn import (
    EMPTY,
    GroundPermutation,
    GroundSequence,
    GroundTaskLeaf,
    ground_htn,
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
