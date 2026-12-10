"""Acciones durativas en las redes de tareas: la red en el tiempo, el plan y sus instantes."""

import pickle
import random

import pytest

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn import (
    EMPTY,
    GroundRunningLeaf,
    GroundTaskLeaf,
    ground_htn,
    leaves,
    overlap,
    permutation,
    sequence,
)
from pyplanner.grounding.htn_task import HTNTask, eligible
from pyplanner.grounding.htn_temporal import Passed, TemporalHTNTask, advanced, preceded
from pyplanner.heuristics import create_heuristic
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.plan import Plan, simulate
from pyplanner.schema import validate_document
from pyplanner.search.config import SearchConfig
from pyplanner.search.engine import EagerSearch, search
from pyplanner.search.result import SearchStatus
from tests.catalog import translated_htn, translated_htn_problems
from tests.htn_time import Checker, Node, Step, best_makespan

# --- La red -------------------------------------------------------------------------------------


def leaf(name: str) -> GroundTaskLeaf:
    return GroundTaskLeaf((name, ()))


A, B, C = leaf("a"), leaf("b"), leaf("c")
RUNNING_A = GroundRunningLeaf(("a", ()))


def names(network: object) -> list[str]:
    return [item.key[0] for _, item in eligible(network)]  # type: ignore[arg-type, union-attr]


def test_overlapping_block_starts_in_the_written_order() -> None:
    assert names(overlap([A, B, C])) == ["a"]
    assert names(overlap([RUNNING_A, B, C])) == ["a", "b"]
    # b espera a que haya empezado todo lo del primero, y en ( ), a que haya acabado.
    assert names(overlap([sequence([RUNNING_A, C]), B])) == ["a"]
    assert names(sequence([RUNNING_A, B])) == ["a"]
    assert overlap([A, EMPTY, overlap([B, C])]) == overlap([A, B, C])
    assert overlap([EMPTY, A]) == A and overlap([]) == EMPTY


def test_running_tasks_are_other_networks() -> None:
    assert RUNNING_A != A and sequence([RUNNING_A, B]) != sequence([A, B])
    assert permutation([B, RUNNING_A]) == permutation([RUNNING_A, B])


def test_leaves_remember_the_steps_before_them() -> None:
    def field(network: object, name: str) -> dict[str, tuple[object, ...]]:
        return {item.key[0]: getattr(item, name) for item in leaves(network)}  # type: ignore[arg-type, union-attr]

    def steps(step: int) -> Passed:
        return Passed(((step, 0.0),), ((step, 0.0),))

    # Al acabar a, lo que va detrás en ( ) no puede ir antes; lo que se solapa con ella, sí.
    network = sequence([overlap([A, B]), C])
    moved = advanced(network, (0, 0), EMPTY, steps(7))
    assert field(moved, "after") == {"b": (), "c": ((7, 0.0),)}
    # La red de un método no empieza antes que el método, y no cuenta para comparar redes.
    inner = preceded(overlap([B, leaf("d")]), steps(3))
    replaced = advanced(sequence([A, C]), (0,), inner, None)
    assert field(replaced, "after") == {"b": ((3, 0.0),), "d": ((3, 0.0),), "c": ()}
    assert replaced == sequence([overlap([B, leaf("d")]), C])
    # Lo que va antes del elemento anterior no es lo último de antes (para !).
    moved = advanced(sequence([A, overlap([B, leaf("d")]), C]), (0,), EMPTY, steps(2))
    assert field(moved, "since") == {"b": ((2, 0.0),), "d": ((2, 0.0),), "c": ()}
    assert field(moved, "over") == {"b": (), "d": (), "c": (2,)}


# --- Planes ---------------------------------------------------------------------------------------


def temporal_task(domain_text: str, problem_text: str) -> TemporalHTNTask:
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    assert isinstance(task, TemporalHTNTask)
    return task


def solved(task: HTNTask) -> Plan | None:
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    if result.plan is None:
        return None
    assert simulate(task, result.plan) is None
    return Plan.from_indices(task, result.plan)


def timed(plan: Plan | None) -> dict[str, tuple[float, float | None]] | None:
    """El instante y la duración de cada acción."""
    if plan is None:
        return None
    return {" ".join((s.name, *s.args)): (s.time or 0.0, s.duration) for s in plan.steps}


TALLER = """
(define (domain taller)
  (:requirements :typing :htn-expansion :durative-actions :negative-preconditions)
  (:predicates (luz) (hecho-a) (hecho-c) (p) (q) (listo))
  (:durative-action a :parameters () :duration (= ?duration 5)
    :condition () :effect (at end (hecho-a)))
  (:durative-action b :parameters () :duration (= ?duration 5) :condition () :effect ())
  (:durative-action tras-a :parameters () :duration (= ?duration 5)
    :condition (at start (hecho-a)) :effect (at end (hecho-c)))
  (:durative-action encender :parameters () :duration (= ?duration 10)
    :condition () :effect (and (at start (luz)) (at end (not (luz)))))
  (:durative-action trabajar :parameters () :duration (= ?duration 5)
    :condition (over all (luz)) :effect ())
  (:durative-action largo :parameters () :duration (= ?duration 15)
    :condition (over all (luz)) :effect ())
  (:durative-action usa-p :parameters () :duration (= ?duration 10)
    :condition (between at start and at end (p)) :effect ())
  (:durative-action quitar-p :parameters () :duration (= ?duration 1)
    :condition () :effect (at start (not (p))))
  (:durative-action poner-q :parameters () :duration (= ?duration 20)
    :condition () :effect (at end (q)))
  (:durative-action acaba-con-q :parameters () :duration (= ?duration 10)
    :condition (at end (q)) :effect ())
  (:durative-action tras-listo :parameters () :duration (= ?duration 5)
    :condition (at start (listo)) :effect ())
  (:durative-action nada :parameters () :duration (= ?duration 0) :condition () :effect ())
  (:action x :parameters () :precondition (hecho-a) :effect ())
  (:action y :parameters () :precondition () :effect ())
  (:task Seguidas :parameters () (:method m1 :precondition () :tasks ((a) (b))))
  (:task Si-a :parameters () (:method m2 :precondition (hecho-a) :tasks ((b))))
  (:task Sin-tareas :parameters () (:method m3 :precondition (hecho-a) :tasks ()))
  (:task Desde-20 :parameters () (:method m4 :precondition () :tasks (((>= ?start 20) (b)))))
)
"""


def taller(tasks: str) -> TemporalHTNTask:
    return temporal_task(
        TALLER,
        f"(define (problem uno) (:domain taller) (:init (p)) (:tasks-goal :tasks {tasks}))",
    )


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # [ ] y < > se solapan, y ( ) pone una detrás de otra, sin separación.
        ("[ (a) (b) ]", {"a": (0, 5), "b": (0, 5)}),
        ("< (a) (b) >", {"a": (0, 5), "b": (0, 5)}),
        ("( (a) (b) )", {"a": (0, 5), "b": (5, 5)}),
        ("[ (a) (tras-a) ]", {"a": (0, 5), "tras-a": (5, 5)}),
        # [ ] empieza sus tareas en el orden escrito: aquí no hay plan, como en SIADEX.
        ("[ (tras-a) (a) ]", None),
        ("< (tras-a) (a) >", {"a": (0, 5), "tras-a": (5, 5)}),
        # Concurrencia obligatoria: la luz solo dura lo que dura encender.
        ("[ (encender) (trabajar) ]", {"encender": (0, 10), "trabajar": (0, 5)}),
        ("[ (encender) (largo) ]", None),
        ("( (encender) (trabajar) )", None),
        ("[ (trabajar) (encender) ]", None),
        # Una condición de principio a fin, y otra al acabar (PDDL; SIADEX la mira al empezar).
        ("[ (usa-p) (quitar-p) ]", {"usa-p": (0, 10), "quitar-p": (10, 1)}),
        ("[ (poner-q) (acaba-con-q) ]", {"poner-q": (0, 20), "acaba-con-q": (10, 10)}),
        # Acciones sin duración, y de duración 0.
        ("( (a) (x) (b) )", {"a": (0, 5), "x": (5, None), "b": (5, 5)}),
        ("[ (a) (y) ]", {"a": (0, 5), "y": (0, None)}),
        ("( (a) (nada) (b) )", {"a": (0, 5), "nada": (5, 0), "b": (5, 5)}),
        # Una tarea compuesta ocupa lo que sus tareas.
        ("( (Seguidas) (tras-a) )", {"a": (0, 5), "b": (5, 5), "tras-a": (10, 5)}),
        ("[ (Seguidas) (tras-a) ]", {"a": (0, 5), "b": (5, 5), "tras-a": (5, 5)}),
        # La precondición de un método y la condición de una inline ordenan en el tiempo.
        ("[ (a) (Si-a) ]", {"a": (0, 5), "b": (5, 5)}),
        ("[ (a) ((Sin-tareas) (b)) ]", {"a": (0, 5), "b": (5, 5)}),
        ("[ (a) (:inline (hecho-a) (listo)) (tras-listo) ]", {"a": (0, 5), "tras-listo": (5, 5)}),
    ],
)
def test_networks_in_time(tasks: str, plan: dict[str, tuple[float, float | None]] | None) -> None:
    assert timed(solved(taller(tasks))) == plan


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # Sobre una acción: su inicio, su fin y su duración.
        ("( (= ?start 10) (a) )", {"a": (10, 5)}),
        ("( (= ?end 10) (a) )", {"a": (5, 5)}),
        ("( (<= ?duration 4) (a) )", None),
        ("( ((and (>= ?start 3) (<= ?end 7)) (a)) )", None),
        ("( ((> ?start 3) (a)) ((< ?end 14) (b)) )", {"a": (3.01, 5), "b": (8.01, 5)}),
        # Las de un bloque son de cada tarea, también de las de los bloques de dentro.
        ("( (= ?start 10) (a) (b) )", None),
        ("[ (= ?end 10) (a) (b) ]", {"a": (5, 5), "b": (5, 5)}),
        ("( (>= ?start 10) [ (a) (b) ] )", {"a": (10, 5), "b": (10, 5)}),
        # Una tarea compuesta es un intervalo que contiene a sus subtareas.
        ("( (= ?start 10) (Seguidas) )", {"a": (10, 5), "b": (15, 5)}),
        ("( (<= ?duration 8) (Seguidas) )", None),
        ("( (<= ?end 9) (Seguidas) )", None),
        ("( (= ?end 20) (Seguidas) )", {"a": (0, 5), "b": (5, 5)}),
        # Lo que va detrás espera a que acabe el intervalo (en SIADEX, solo a sus subtareas).
        ("( ((= ?duration 12) (Seguidas)) (x) )", {"a": (0, 5), "b": (5, 5), "x": (12, None)}),
        ("( ((>= ?end 30) (Seguidas)) (x) )", {"a": (0, 5), "b": (5, 5), "x": (30, None)}),
        ("( (a) ((= ?duration 3) (Sin-tareas)) (b) )", {"a": (0, 5), "b": (8, 5)}),
        # ! empieza justo al acabar lo anterior, que se retrasa si hace falta.
        ("( (a) !(b) )", {"a": (0, 5), "b": (5, 5)}),
        ("( (a) ((= ?start 9) !(b)) )", {"a": (4, 5), "b": (9, 5)}),
        ("( [ (a) (encender) ] !(b) )", {"a": (5, 5), "encender": (0, 10), "b": (10, 5)}),
        (
            "( (encender) !(Seguidas) (x) )",
            {"encender": (0, 10), "a": (10, 5), "b": (15, 5), "x": (20, None)},
        ),
        ("( (a) (:inline (hecho-a) ()) !(b) )", {"a": (0, 5), "b": (5, 5)}),
        ("( !(a) (b) )", {"a": (0, 5), "b": (5, 5)}),
        # Una rama sin acciones no cuenta; si no hay ninguna, cuenta lo de antes del bloque.
        (
            "( (a) [ (Sin-tareas) (encender) ] !(b) )",
            {"a": (0, 5), "encender": (5, 10), "b": (15, 5)},
        ),
        ("( (a) [ (Sin-tareas) (Sin-tareas) ] !(b) )", {"a": (0, 5), "b": (5, 5)}),
        # Detrás de un intervalo que se alarga, cuando acaba el intervalo.
        ("( ((= ?duration 12) (Seguidas)) !(x) )", {"a": (0, 5), "b": (5, 5), "x": (12, None)}),
    ],
)
def test_time_constraints_and_immediate_tasks(
    tasks: str, plan: dict[str, tuple[float, float | None]] | None
) -> None:
    assert timed(solved(taller(tasks))) == plan


def test_immediate_tasks_delay_what_goes_before_them() -> None:
    # b empieza en 20 como pronto: a se retrasa hasta acabar en ese instante.
    plan = timed(solved(taller("( (a) !(Desde-20) )")))
    assert plan == {"a": (15, 5), "b": (20, 5)}


def test_constraints_on_domains_without_durative_actions() -> None:
    text = """
    (define (domain instantes) (:requirements :htn-expansion :durative-actions)
      (:predicates (p)) (:action x :parameters () :precondition () :effect (p))
      (:action y :parameters () :precondition (p) :effect ()))
    """
    problem = """(define (problem uno) (:domain instantes) (:init)
      (:tasks-goal :tasks ( ((= ?start 4) (x)) ((>= ?start 6) (y)) )))"""
    assert timed(solved(temporal_task(text, problem))) == {"x": (4, None), "y": (6, None)}


def test_constraints_depend_on_functions() -> None:
    values = "(= (tiempo s1 s2) 3) (= (tiempo s2 s3) 4) (= (tiempo s1 s1) 5)"
    plan = timed(solved(reparto("( (Salir c1 s1) )", values)))
    assert plan == {"mirar c1": (5, 1)}
    # Su valor es el de cuando empieza la tarea: (nivel) pasa a 1 al acabar la primera.
    plan = timed(solved(reparto("( (mirar c1) ((= ?start (+ (nivel) 6)) (mirar c2)) )", values)))
    assert plan == {"mirar c1": (0, 1), "mirar c2": (7, 1)}
    # Si no está definido, la tarea no puede empezar.
    assert solved(reparto("( (Salir c1 s1) )")) is None


DEPOSITO = """
    (define (domain deposito)
      (:requirements :htn-expansion :durative-actions :fluents)
      (:functions (nivel) (agua))
      (:durative-action llenar :parameters ()
        :duration (and (>= ?duration 1) (<= ?duration 9))
        :condition () :effect (at end (increase (nivel) ?duration)))
      (:durative-action regar :parameters () :duration (= ?duration 10)
        :condition () :effect (increase (agua) (* #t 2)))
      (:action con-6 :parameters () :precondition (>= (nivel) 6) :effect ())
      (:action con-8 :parameters () :precondition (>= (agua) 8) :effect ())
      (:action x :parameters () :precondition () :effect ()))
"""


def deposito(tasks: str) -> TemporalHTNTask:
    return temporal_task(
        DEPOSITO,
        f"""(define (problem uno) (:domain deposito) (:init (= (nivel) 0) (= (agua) 0))
          (:tasks-goal :tasks {tasks}))""",
    )


def test_durations_that_are_not_fixed() -> None:
    plan = timed(solved(deposito("( (llenar) (con-6) )")))
    assert plan == {"llenar": (0, 6), "con-6": (6, None)}
    # Con una restricción sobre la duración, que aquí solo deja 5.
    assert solved(deposito("( ((<= ?duration 5) (llenar)) (con-6) )")) is None


def test_continuous_effects() -> None:
    # A 2 por unidad de tiempo, hay 8 a los 4: con-8 cabe a mitad del riego.
    plan = timed(solved(deposito("[ (regar) ((<= ?end 7) (con-8)) ]")))
    assert plan == {"regar": (0, 10), "con-8": (4, None)}
    assert solved(deposito("[ (regar) ((<= ?end 3) (con-8)) ]")) is None


def test_constraints_on_values_that_depend_on_time_are_not_supported() -> None:
    with pytest.raises(UnsupportedFeatureError, match="depende de cuándo"):
        deposito("( (llenar) ((>= ?start (nivel)) (x)) )")


def test_exhausting_the_queue_proves_there_is_no_plan() -> None:
    # La primera pasada descarta estados repetidos con otra línea temporal; la segunda, no.
    task = taller("< (a) (b) ((<= ?end 4) (encender)) >")
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    assert result.status is SearchStatus.UNSOLVABLE


def test_a_plan_lost_by_merging_states_is_found_in_the_second_pass() -> None:
    texts = random_problem(4259, ["()", "<>"], timed=True)
    task = temporal_task(*texts)
    config = SearchConfig("gbfs-hadd", "gbfs", "hadd")
    first = EagerSearch(task, config, create_heuristic("hadd", task), None, None, None).run()
    assert first.status is SearchStatus.FAILED
    plan = solved(task)
    assert plan is not None and checked(*texts, plan)


def test_an_action_does_not_overlap_itself() -> None:
    plan = solved(taller("[ (b) (b) ]"))
    assert plan is not None
    assert [(s.name, s.time) for s in plan.steps] == [("b", 0), ("b", 5)]


def test_plan_output() -> None:
    plan = solved(taller("( (Seguidas) (x) )"))
    assert plan is not None
    assert plan.to_ipc() == (
        "==>\n3 0.000: (a) [5.000]\n4 5.000: (b) [5.000]\n2 10.000: (x)\n"
        "root 1 2\n1 Seguidas -> m1 3 4\n<==\n; makespan = 10\n"
    )
    document = plan.to_dict()
    validate_document(document)
    assert document["steps"][1] == {"name": "b", "args": [], "id": 4, "time": 5, "duration": 5}


def test_identifiers_follow_the_order_in_time() -> None:
    # b se busca después de a, pero la descomposición no depende de cuál salga antes.
    plan = solved(taller("[ (poner-q) ((a) (b)) (y) ]"))
    assert plan is not None and plan.decomposition is not None
    shown = dict(zip(plan.decomposition.actions, (s.name for s in plan.steps), strict=True))
    assert [shown[i] for i in plan.decomposition.root] == ["poner-q", "a", "b", "y"]


def test_temporal_tasks_survive_pickle() -> None:
    task = taller("[ (encender) (trabajar) ]")
    restored = pickle.loads(pickle.dumps(task))
    assert restored.init == task.init
    assert timed(solved(restored)) == {"encender": (0, 10), "trabajar": (0, 5)}


# --- Parámetros, números y control ----------------------------------------------------------

REPARTO = """
(define (domain reparto)
  (:requirements :typing :htn-expansion :durative-actions :fluents :negative-preconditions)
  (:types sitio camion)
  (:predicates (en ?c - camion ?s - sitio) (junto ?s ?t - sitio) (visto ?s - sitio)
               (listo ?c - camion))
  (:functions (tiempo ?s ?t - sitio) (gasto) (nivel) (guardado))
  (:durative-action ir :parameters (?c - camion ?de ?a - sitio)
    :duration (= ?duration (tiempo ?de ?a))
    :condition (and (en ?c ?de) (over all (junto ?de ?a)))
    :effect (and (at start (not (en ?c ?de))) (at end (en ?c ?a))
                 (at end (increase (gasto) (* 2 ?duration)))))
  (:durative-action mirar :parameters (?c - camion) :duration (= ?duration 1)
    :condition (at start (and (en ?c ?s - sitio) (junto ?s ?t)))
    :effect (at end (increase (nivel) 1)))
  (:durative-action avisar-al-ultimo :parameters (?s - sitio) :duration (= ?duration 1)
    :condition (at start (and (! (:sortby ?c :desc (en ?c ?s))) (listo ?c)))
    :effect (at end (visto ?s)))
  (:action gastado :parameters () :precondition (= (gasto) 14) :effect ())
  (:action guardado-0 :parameters () :precondition (= (guardado) 0) :effect ())
  (:task Llevar :parameters (?c - camion ?a - sitio)
    (:method ya :precondition (en ?c ?a) :tasks ())
    (:method paso :precondition (en ?c ?de)
      :tasks ((ir ?c ?de ?por) (Llevar ?c ?a))))
  (:task Salir :parameters (?c - camion ?s - sitio)
    (:method m :precondition (bind ?v (tiempo ?s ?s)) :tasks (((>= ?start ?v) (mirar ?c)))))
  (:task Guardar :parameters (?c - camion)
    (:method m :precondition (bind ?v (nivel))
      :tasks ((mirar ?c) (:inline () (assign (guardado) ?v)) (guardado-0))))
)
"""


def reparto(tasks: str, values: str = "(= (tiempo s1 s2) 3) (= (tiempo s2 s3) 4)") -> HTNTask:
    return temporal_task(
        REPARTO,
        f"""(define (problem uno) (:domain reparto) (:objects s1 s2 s3 - sitio c1 c2 - camion)
        (:init (en c1 s1) (en c2 s1) (junto s1 s2) (junto s2 s3) (= (gasto) 0) (= (nivel) 0)
          (= (guardado) 9) {values})
        (:tasks-goal :tasks {tasks}))""",
    )


def test_durations_and_duration_in_effects() -> None:
    plan = timed(solved(reparto("( (Llevar c1 s3) (gastado) )")))
    assert plan == {"ir c1 s1 s2": (0, 3), "ir c1 s2 s3": (3, 4), "gastado": (7, None)}


def test_temporal_hddl_collection() -> None:
    (pair,) = (
        (domain, problem)
        for collection, _, domain, problem in translated_htn_problems(translated_htn())
        if collection == "hddl-2.1/transport"
    )
    plan = solved(temporal_task(*pair))
    assert plan is not None and checked(*pair, plan)


def test_undefined_durations_cannot_be_used() -> None:
    assert solved(reparto("((Llevar c1 s3))", "(= (tiempo s1 s2) 3)")) is None


def test_free_variables_of_one_moment() -> None:
    assert timed(solved(reparto("((mirar c1))"))) == {"mirar c1": (0, 1)}


def test_search_control_in_a_durative_action() -> None:
    # El corte se queda con c2, el último de los dos camiones que hay en s1.
    plan = timed(solved(reparto("((avisar-al-ultimo s1))", "(listo c2)")))
    assert plan == {"avisar-al-ultimo s1": (0, 1)}
    assert solved(reparto("((avisar-al-ultimo s1))", "(listo c1)")) is None


def test_captured_bind_over_a_durative_action() -> None:
    plan = timed(solved(reparto("((Guardar c1))")))
    assert plan == {"mirar c1": (0, 1), "guardado-0": (1, None)}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            ":tasks ((mirar ?c) (:inline",
            ":tasks (((>= ?start ?v) (mirar ?c)) (:inline",
            "'\\?v' en una restricción de tiempo",
        ),
        ("(over all (junto ?de ?a))", "(at 2 (junto ?de ?a))", "instante intermedio"),
        (
            "(over all (junto ?de ?a))",
            "(between at start and at 2 (junto ?de ?a))",
            "instante intermedio",
        ),
        ("(and (en ?c ?de) (over", "(and (en ?c ?s - sitio) (at end (visto ?s)) (over", "dos mom"),
        ("(at end (increase (nivel) 1))", "(at end (visto ?t))", "efecto o la dur"),
    ],
)
def test_not_yet_supported(old: str, new: str, message: str) -> None:
    assert REPARTO.count(old) == 1
    text = REPARTO.replace(old, new)
    problem = """(define (problem uno) (:domain reparto) (:objects s1 - sitio c1 - camion)
      (:init (en c1 s1)) (:tasks-goal :tasks ((Llevar c1 s1))))"""
    with pytest.raises(UnsupportedFeatureError, match=message):
        temporal_task(text, problem)


# --- Al azar, contra el comprobador y el oráculo -------------------------------------------------


def _literal(r: random.Random, negated: float = 0.35) -> str:
    atom = f"({r.choice('fgh')})"
    return f"(not {atom})" if r.random() < negated else atom


def _constraint(r: random.Random) -> str:
    variable = r.choice(["?start", "?end", "?end", "?duration", "?duration"])
    return f"({r.choice(['=', '<=', '<=', '>='])} {variable} {r.choice([2, 3, 4, 5, 6])})"


def random_problem(seed: int, brackets: list[str], timed: bool = False) -> tuple[str, str]:
    """Un dominio con tres acciones durativas, una sin duración y dos tareas compuestas. Con
    ``timed``, las redes llevan restricciones de tiempo y tareas inmediatas."""
    r = random.Random(seed)
    parts = []
    for i in range(3):
        conditions = " ".join(
            f"({r.choice(['at start', 'over all', 'at end'])} {_literal(r)})"
            for _ in range(r.choice([0, 1, 1, 2]))
        )
        effects = " ".join(
            f"({r.choice(['at start', 'at end', 'at end'])} {_literal(r, 0.45)})"
            for _ in range(r.choice([1, 2, 2]))
        )
        parts.append(
            f"(:durative-action d{i} :parameters () :duration (= ?duration {r.choice([1, 2, 3])})"
            f" :condition (and {conditions}) :effect (and {effects}))"
        )
    condition = _literal(r) if r.random() < 0.5 else "()"
    parts.append(f"(:action x :parameters () :precondition {condition} :effect {_literal(r)})")

    def network(pool: list[str], size: int) -> str:
        block = r.choice(brackets)
        items = []
        for _ in range(size):
            item = f"({r.choice(pool)})"
            if timed and r.random() < 0.25:
                item = f"!{item}"
            elif timed and r.random() < 0.35:
                item = f"({_constraint(r)} {item})"
            items.append(item)
        if timed and r.random() < 0.15:
            items.insert(0, _constraint(r))
        return f"{block[0]} {' '.join(items)} {block[1]}"

    for t in range(2):
        methods = " ".join(
            f"(:method m{t}{j} :precondition {_literal(r) if r.random() < 0.6 else '()'}"
            f" :tasks {network(['d0', 'd1', 'd2', 'x'], r.choice([1, 2, 2]))})"
            for j in range(r.choice([1, 2]))
        )
        parts.append(f"(:task t{t} :parameters () {methods})")
    goal = network(["t0", "t1", "t0", "d0", "d1"], 2)
    init = " ".join(f"({f})" for f in "fgh" if r.random() < 0.5)
    domain = (
        "(define (domain azar) (:requirements :htn-expansion :durative-actions"
        f" :negative-preconditions) (:predicates (f) (g) (h)) {' '.join(parts)})"
    )
    return domain, f"(define (problem p) (:domain azar) (:init {init}) (:tasks-goal :tasks {goal}))"


def checked(domain_text: str, problem_text: str, plan: Plan) -> bool:
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    tree = plan.decomposition
    assert tree is not None
    steps = [
        Step(ident, s.name, s.args, s.time or 0.0, s.duration)
        for ident, s in zip(tree.actions, plan.steps, strict=True)
    ]
    nodes = [Node(n.ident, n.name, n.args, n.method, n.subtasks) for n in tree.tasks]
    return Checker(domain, problem).check(steps, nodes, tree.root)


def test_random_plans_are_valid_and_none_is_missed() -> None:
    # Como mucho hay cuatro acciones de duración 3: la última empieza, como tarde, en 9.
    found = 0
    for seed in range(20):
        texts = random_problem(seed, ["()", "<>"])
        domain = load_domain(parse_hpdl(texts[0]))
        best = best_makespan(domain, load_problem(parse_hpdl(texts[1]), domain), 9)
        plan = solved(temporal_task(*texts))
        assert (plan is None) == (best is None), seed
        if plan is not None:
            assert best is not None and plan.makespan is not None
            assert plan.makespan >= best and checked(*texts, plan), seed
            found += 1
    assert found > 5


def test_random_constraints_and_immediate_tasks() -> None:
    found = 0
    for seed in range(40):
        texts = random_problem(seed, ["()", "<>"], timed=True)
        domain = load_domain(parse_hpdl(texts[0]))
        best = best_makespan(domain, load_problem(parse_hpdl(texts[1]), domain), 7)
        plan = solved(temporal_task(*texts))
        if plan is None:
            assert best is None, seed
            continue
        assert plan.makespan is not None and checked(*texts, plan), seed
        assert best is None or plan.makespan >= best, seed
        found += 1
    assert found > 5


@pytest.mark.parametrize("timed_networks", [False, True])
def test_random_plans_with_overlapping_blocks_are_valid(timed_networks: bool) -> None:
    found = 0
    for seed in range(120):
        texts = random_problem(seed, ["()", "<>", "[]", "[]"], timed_networks)
        plan = solved(temporal_task(*texts))
        if plan is not None:
            assert checked(*texts, plan), seed
            found += 1
    assert found > 20


def test_the_checker_rejects_wrong_plans() -> None:
    texts = (
        TALLER,
        "(define (problem uno) (:domain taller) (:init (p)) (:tasks-goal :tasks [ (a) (Si-a) ]))",
    )
    domain = load_domain(parse_hpdl(texts[0]))
    checker = Checker(domain, load_problem(parse_hpdl(texts[1]), domain))
    nodes = [Node(2, "si-a", (), "m2", (3,))]

    def valid(start_b: float, length: float = 5.0) -> bool:
        steps = [Step(1, "a", (), 0.0, 5.0), Step(3, "b", (), start_b, length)]
        return checker.check(steps, nodes, (1, 2))

    assert valid(5.0) and valid(7.0)
    assert not valid(4.0)  # el método necesita lo que a da al acabar
    assert not valid(5.0, 6.0)  # b dura 5
