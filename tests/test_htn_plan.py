"""Planes jerárquicos: la descomposición, la validación interna y la salida."""

from collections import Counter

import pytest

from pyplanner.grounding.htn import GroundTaskLeaf, ground_htn, leaves
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.names import fold
from pyplanner.plan import Plan, simulate
from pyplanner.plan.htn import decompose
from pyplanner.planner import solve
from pyplanner.search.config import PRESETS, SearchConfig
from pyplanner.search.engine import search
from tests.test_htn_grounding import load


@pytest.fixture(scope="module")
def task() -> HTNTask:
    return HTNTask.from_grounding(ground_htn(*load()))


@pytest.fixture(scope="module")
def steps(task: HTNTask) -> tuple[int, ...]:
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    assert result.plan is not None
    return result.plan


def test_simulate_accepts_the_plan(task: HTNTask, steps: tuple[int, ...]) -> None:
    assert simulate(task, steps) is None


def test_simulate_rejects_steps_out_of_the_network(task: HTNTask, steps: tuple[int, ...]) -> None:
    # Sin descomponer la raíz, ninguna primitiva tiene dónde ir.
    primitive = next(i for i in steps if task.is_step(task.action_at(i)))
    assert "no es aplicable" in (simulate(task, (primitive, *steps)) or "")
    # Sin el último paso, la red no queda vacía.
    assert simulate(task, steps[:-1]) == "el plan no alcanza el objetivo"


def test_decomposition_is_a_tree(task: HTNTask, steps: tuple[int, ...]) -> None:
    decomposition = decompose(task, steps)
    tasks = {item.ident: item for item in decomposition.tasks}
    assert len(tasks) == len(decomposition.tasks)
    children = Counter(child for item in decomposition.tasks for child in item.subtasks)
    referenced = Counter(decomposition.root) + children
    # Cada tarea y cada acción sale una sola vez: en la raíz o como subtarea de otra.
    assert all(times == 1 for times in referenced.values())
    assert set(tasks) | set(decomposition.actions) <= set(referenced)
    assert len(decomposition.actions) == sum(1 for i in steps if task.is_step(task.action_at(i)))


def test_subtasks_are_the_method_network(task: HTNTask, steps: tuple[int, ...]) -> None:
    decomposition = decompose(task, steps)
    names = {item.ident: item.name for item in decomposition.tasks}
    actions = [task.action_at(i) for i in steps if task.is_step(task.action_at(i))]
    names.update(
        (ident, action.name) for ident, action in zip(decomposition.actions, actions, strict=True)
    )
    instances = {(m.task, m.name): m for m in task.instances.values()}
    for item in decomposition.tasks:
        key = ((fold(item.name), tuple(map(fold, item.args))), fold(item.method))
        candidates = [m for k, m in instances.items() if k == key]
        assert candidates, item
        expected = Counter(
            leaf.key[0]
            for leaf in leaves(candidates[0].network)
            if isinstance(leaf, GroundTaskLeaf)
        )
        assert Counter(names[child] for child in item.subtasks) == expected


def test_plan_output(task: HTNTask, steps: tuple[int, ...]) -> None:
    plan = Plan.from_indices(task, steps)
    assert [(s.name, s.args) for s in plan.steps] == [("montar", ("V1", "A"))] * 2
    assert plan.cost == 2 and plan.decomposition is not None
    lines = plan.to_ipc().splitlines()
    assert lines[0] == "==>" and lines[-2] == "<==" and lines[-1] == "; cost = 2 (unit cost)"
    (root,) = (line for line in lines if line.startswith("root"))
    assert root.split()[1:] == [str(i) for i in plan.decomposition.root]
    methods = [line for line in lines if " -> " in line]
    assert len(methods) == len(plan.decomposition.tasks)
    assert any(line.split(" -> ")[0].split()[1:] == ["todo", "V1", "V1"] for line in methods)
    document = plan.to_dict()
    assert [step["id"] for step in document["steps"]] == list(plan.decomposition.actions)


def test_solve_hpdl() -> None:
    domain, problem = load()
    result = solve(domain, problem, [PRESETS["gbfs-tff-pref"]])
    assert result.plan is not None and result.plan.decomposition is not None
    assert isinstance(result.task, HTNTask)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_solve_hpdl_with_a_portfolio() -> None:
    from pyplanner.search import portfolio_for_cores

    domain, problem = load()
    configs = list(portfolio_for_cores(2, hierarchical=True))
    result = solve(domain, problem, configs, time_limit=60)
    assert result.portfolio is not None and set(result.portfolio.results) == {
        c.name for c in configs
    }
    assert result.plan is not None and result.plan.cost == 2


BOCADILLOS = """
(define (domain Bocadillos)
  (:requirements :typing :htn-expansion)
  (:types nino bocadillo pan relleno - object)
  (:predicates (esperando ?n - nino) (libre ?s - bocadillo) (hecho ?s - bocadillo)
               (servido ?n - nino) (de_pan ?p - pan) (de_relleno ?r - relleno))
  (:action hacer
    :parameters (?s - bocadillo ?p - pan ?r - relleno)
    :precondition (libre ?s)
    :effect (and (not (libre ?s)) (hecho ?s)))
  (:action dar
    :parameters (?s - bocadillo ?n - nino)
    :precondition (and (hecho ?s) (esperando ?n))
    :effect (and (not (hecho ?s)) (not (esperando ?n)) (servido ?n)))
  (:task servir
    :parameters (?n - nino)
    (:method con-pan
      :precondition (and (esperando ?n) (libre ?s) (de_pan ?p) (de_relleno ?r))
      :tasks ((hacer ?s ?p ?r) (dar ?s ?n))))
)
"""


def test_local_variables_are_chosen_apart() -> None:
    """El pan y el relleno solo los usa hacer, y lo que se dice de ellos es estático: se eligen
    en una tarea auxiliar, y el método solo se instancia por niño y bocadillo."""
    from pyplanner.hpdl.parser import parse_hpdl
    from pyplanner.loader import load_domain, load_problem

    names = " ".join(f"N{i}" for i in range(4))
    problem_text = f"""
    (define (problem Merienda) (:domain Bocadillos)
      (:objects {names} - nino S0 S1 - bocadillo P0 P1 P2 - pan R0 R1 R2 - relleno)
      (:init {" ".join(f"(esperando N{i})" for i in range(4))} (libre S0) (libre S1)
             (de_pan P0) (de_pan P1) (de_pan P2) (de_relleno R0) (de_relleno R1) (de_relleno R2))
      (:tasks-goal :tasks ((servir N0) (servir N1))))
    """
    domain = load_domain(parse_hpdl(BOCADILLOS))
    problem = load_problem(parse_hpdl(problem_text), domain)
    grounding = ground_htn(domain, problem)
    serve = [i for i in grounding.instances.values() if i.task[0] == "servir"]
    assert serve and all(len(i.binding) == 2 for i in serve)  # el niño y el bocadillo
    picks = [i for i in grounding.instances.values() if i.task[0] == "servir@con-pan@aux0"]
    assert len(picks) == 2 * 3 * 3  # bocadillo, pan y relleno
    result = solve(domain, problem, [PRESETS["gbfs-tff-pref"]])
    assert result.plan is not None and result.plan.decomposition is not None
    decomposition = result.plan.decomposition
    assert all("@" not in item.name for item in decomposition.tasks)
    steps = zip(decomposition.actions, result.plan.steps, strict=True)
    names_of = {ident: step.name for ident, step in steps}
    for item in decomposition.tasks:
        assert [names_of[child] for child in item.subtasks] == ["hacer", "dar"]
