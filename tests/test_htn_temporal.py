"""Acciones durativas en las redes de tareas: la red en el tiempo, el plan y sus instantes."""

import pickle
import random
import re
from typing import cast

import pytest

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding import htn_windows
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
from pyplanner.names import fold
from pyplanner.plan import Plan, simulate
from pyplanner.plan.htn import Decomposition, Instants
from pyplanner.planner import solve
from pyplanner.schema import validate_document
from pyplanner.search.config import PRESETS, SearchConfig
from pyplanner.search.engine import EagerSearch, search
from pyplanner.search.result import SearchResult, SearchStatus
from tests.catalog import (
    check_hierarchy,
    translated_htn,
    translated_htn_problems,
    translated_problem,
    validate_hpdl,
)
from tests.htn_time import Checker, Node, Step, Written, best_makespan

# --- La red -------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def by_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las pruebas de este fichero miran las ventanas por intervalos, que con pocas ventanas no se
    usarían: se despliegan (ver test_few_windows_are_unfolded)."""
    monkeypatch.setattr(htn_windows, "UNFOLD_LIMIT", -1)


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


def temporal_task(domain_text: str, problem_text: str, separation: float = 0.0) -> TemporalHTNTask:
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    task = HTNTask.from_grounding(ground_htn(domain, problem), separation)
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


def test_an_inline_does_not_tie_what_comes_later_to_the_beginning() -> None:
    # Una inline deja pasar lo que la precede, pero solo cuenta si no hay nada más cercano: también
    # al entrar en la segunda tarea, cuya primera acción va justo detrás de la primera.
    text = TALLER.replace(
        "(:task Sin-tareas",
        "(:task Con-inline :parameters () (:method m5 :precondition ()"
        " :tasks < !(a) (:inline () (listo)) >))\n  (:task Sin-tareas",
    )
    task = temporal_task(
        text,
        "(define (problem uno) (:domain taller) (:init (p))"
        " (:tasks-goal :tasks ( (Con-inline) (Con-inline) !(b) )))",
    )
    plan = solved(task)
    assert plan is not None
    assert [(s.name, s.time) for s in plan.steps] == [("a", 0), ("a", 5), ("b", 10)]


def test_what_follows_a_stretched_task_agrees_on_its_end() -> None:
    # La tarea inmediata empieza justo cuando acaba la alargada, y lo demás, no antes: si una no
    # puede hasta 20, la alargada acaba en 20 para todas.
    tasks = "( ((>= ?end 6) (Seguidas)) [ (poner-q) !(Desde-20) ] )"
    plan = solved(taller(tasks))
    assert plan is not None
    assert [(s.name, s.time) for s in plan.steps] == [
        ("a", 0), ("b", 5), ("poner-q", 20), ("b", 20),
    ]  # fmt: skip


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


#: El depósito sin efectos continuos: HPDL, sin la separación de PDDL 2.1.
SIN_RIEGO = re.sub(r"\(:durative-action regar .*?\(\* #t 2\)\)\)", "", DEPOSITO, flags=re.S)


def deposito(tasks: str, domain: str = DEPOSITO) -> TemporalHTNTask:
    return temporal_task(
        domain,
        f"""(define (problem uno) (:domain deposito) (:init (= (nivel) 0) (= (agua) 0))
          (:tasks-goal :tasks {tasks}))""",
    )


def test_durations_that_are_not_fixed() -> None:
    plan = timed(solved(deposito("( (llenar) (con-6) )", SIN_RIEGO)))
    assert plan == {"llenar": (0, 6), "con-6": (6, None)}
    # Con una restricción sobre la duración, que aquí solo deja 5.
    assert solved(deposito("( ((<= ?duration 5) (llenar)) (con-6) )", SIN_RIEGO)) is None


def test_separation_with_continuous_effects() -> None:
    # Sin efectos continuos, con-6 empieza cuando acaba llenar, que consigue su condición, como en
    # SIADEX. Con ellos (HPDL+, que SIADEX no admite), ε después, como en PDDL 2.1: VAL lo exige.
    assert "#t" not in SIN_RIEGO
    assert deposito("( (x) )", SIN_RIEGO).epsilon == 0
    plan = timed(solved(deposito("( (llenar) (con-6) )")))
    assert plan == {"llenar": (0, 6), "con-6": (6.01, None)}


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
    texts = random_problem(447, ["()", "<>"], timed=True, windows=True)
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
        "==>\n3 0.000000: (a) [5.000000]\n4 5.000000: (b) [5.000000]\n2 10.000000: (x)\n"
        "root 1 2\n1 Seguidas -> m1 3 4\n<==\n"
        "; instants\n; method 1 0.000000\n; end 1 10.000000\n; makespan = 10\n"
    )
    document = plan.to_dict()
    validate_document(document)
    assert document["steps"][1] == {"name": "b", "args": [], "id": 4, "time": 5, "duration": 5}
    decomposition = document["decomposition"]
    assert (decomposition["methods"], decomposition["ends"]) == ({"1": 0}, {"1": 10})
    assert decomposition["inlines"] == []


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


def test_satellite_with_turn_times() -> None:
    # El problema de satellite de HDDL 2.1 con los tiempos de giro que le faltaban
    # (propios/satellite-hddl21): solo tiene solución intercalando las cuatro observaciones, con
    # la red traducida con < >.
    written = translated_problem("propios/satellite-hddl21", "p01")
    assert search(temporal_task(*written), PRESETS["gbfs-tff-pref-tb"]).plan is None
    pair = translated_problem("propios/satellite-hddl21", "p01", parallel="angles")
    task = temporal_task(*pair)
    result = search(task, PRESETS["gbfs-tff-pref-tb"])
    assert result.plan is not None and simulate(task, result.plan) is None
    assert checked(*pair, Plan.from_indices(task, result.plan))


def test_the_plan_writes_the_instants_of_its_decomposition() -> None:
    # Las restricciones alargan Llevar hasta 12, aunque lo de dentro acaba en 7: su fin es 12, y
    # gastado va detrás. El método de cada Llevar va cuando acaba lo anterior.
    plan = solved(reparto("( ((>= ?duration 12) (Llevar c1 s3)) (gastado) )"))
    assert plan is not None and plan.instants is not None
    assert plan.instants.methods == {1: 0, 4: 3, 6: 7}
    assert plan.instants.ends == {1: 12, 4: 7, 6: 7}
    assert "<==\n; instants\n; method 1 0.000000\n; end 1 12.000000\n" in plan.to_ipc()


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


# --- Ventanas y literales temporizados ------------------------------------------------------

TIENDA = """
(define (domain tienda)
  (:requirements :htn-expansion :durative-actions :timed-initial-literals
                 :negative-preconditions :conditional-effects)
  (:predicates (abierta) (reparto) (hecho) (avisado))
  (:durative-action vender :parameters () :duration (= ?duration 5)
    :condition (over all (abierta)) :effect (at end (hecho)))
  (:durative-action limpiar :parameters () :duration (= ?duration 4)
    :condition (over all (not (abierta))) :effect ())
  (:durative-action recibir :parameters () :duration (= ?duration 3)
    :condition (and (over all (abierta)) (at end (reparto))) :effect ())
  (:durative-action esperar :parameters () :duration (= ?duration 12) :condition () :effect ())
  (:action abrir :parameters () :precondition () :effect (abierta))
  (:action cerrar :parameters () :precondition () :effect (not (abierta)))
  (:action avisar :parameters () :precondition () :effect (when (abierta) (avisado)))
  (:action comprobar :parameters () :precondition (avisado) :effect ())
  (:task Atender :parameters ()
    (:method con-cliente :precondition (abierta) :tasks ((esperar))))
  (:task Elegir :parameters ()
    (! (:method dentro :precondition (abierta) :tasks ((vender)))
       (:method fuera :precondition () :tasks ((esperar)))))
)
"""


HORIZON_60 = "(:customization (= :time-horizon-limit 60))"


def tienda(init: str, tasks: str, more: str = "", changed: bool = False) -> TemporalHTNTask:
    """Sin ``changed``, sin las acciones que abren y cierran: las ventanas van por intervalos."""
    text = TIENDA
    if not changed:
        for line in ("(:action abrir", "(:action cerrar", "(:action avisar", "(:action comprobar"):
            start = text.index(line)
            text = text[:start] + text[text.index("\n", start) + 1 :]
        start = text.index("(:task Elegir")
        text = text[:start] + ")"
    return temporal_task(
        text,
        f"""(define (problem uno) (:domain tienda) {more} (:init {init})
          (:tasks-goal :tasks {tasks}))""",
    )


@pytest.mark.parametrize(
    ("init", "tasks", "plan"),
    [
        ("(between 10 and 20 (abierta))", "((vender))", {"vender": (10, 5)}),
        # Los extremos cuentan, y lo que no cabe espera a la siguiente.
        ("(between 10 and 15 (abierta))", "((vender))", {"vender": (10, 5)}),
        ("(between 10 and 14 (abierta))", "((vender))", None),
        (
            "(between 0 and 4 (abierta)) (between 7 and 12 (abierta))",
            "((vender))",
            {"vender": (7, 5)},
        ),
        (
            "(between 0 and 8 and every 16 (abierta))",
            "((esperar) (vender))",
            {"esperar": (0, 12), "vender": (24, 5)},
        ),
        # Las que se tocan o se pisan son una.
        (
            "(between 0 and 3 (abierta)) (between 3 and 9 (abierta))",
            "((vender))",
            {"vender": (0, 5)},
        ),
        # Cuándo no es cierto: antes de abrir, entre dos y después.
        ("(between 2 and 8 and every 4 (abierta))", "((limpiar))", {"limpiar": (8, 4)}),
        ("(between 4 and 8 (abierta))", "((limpiar))", {"limpiar": (0, 4)}),
        # Literales temporizados.
        ("(at 6 (abierta))", "((vender))", {"vender": (6, 5)}),
        ("(abierta) (at 3 (not (abierta))) (at 9 (abierta))", "((vender))", {"vender": (9, 5)}),
        # Dos ventanas a la vez, una toda la acción y otra al acabar.
        (
            "(between 0 and 9 and every 3 (abierta)) (between 13 and 16 (reparto))",
            "((recibir))",
            {"recibir": (12, 3)},
        ),
        (
            "(between 0 and 9 and every 3 (abierta)) (between 10 and 11 (reparto))",
            "((recibir))",
            None,
        ),
        # El método se aplica cuando se abre (en SIADEX, sus tareas pueden empezar antes).
        ("(between 10 and 20 (abierta))", "((Atender))", {"esperar": (10, 12)}),
        # Abierta y cerrada en el instante en que cambia, pero en orden: después de vender hasta
        # el cierre, limpiar cabe; después de atender al abrir, hay que esperar a que cierre.
        (
            "(between 0 and 5 (abierta))",
            "((vender) (limpiar))",
            {"vender": (0, 5), "limpiar": (5, 4)},
        ),
        ("(between 4 and 30 (abierta))", "[ (Atender) ]", {"esperar": (4, 12)}),
    ],
)
def test_windows_by_intervals(
    init: str, tasks: str, plan: dict[str, tuple[float, float | None]] | None
) -> None:
    task = tienda(init, tasks)
    assert not task.literals  # no están en el estado ni son pasos
    assert timed(solved(task)) == plan


def test_two_periodic_windows_that_never_meet() -> None:
    # De 0 a 2 y de 3 a 5, cada 6: recibir necesita las dos a la vez.
    init = "(between 0 and 2 and every 4 (abierta)) (between 3 and 5 and every 4 (reparto))"
    assert solved(tienda(init, "((recibir))")) is None


def test_the_plan_gives_the_dates() -> None:
    more = """(:customization (= :time-format "%d/%m/%Y %H:%M") (= :time-unit :minutes)
               (= :time-start "01/03/2027 08:00"))"""
    task = tienda(
        '(between "01/03/2027 09:30" and "01/03/2027 12:00" (abierta))', "((vender))", more
    )
    plan = solved(task)
    assert plan is not None
    (step,) = plan.steps
    assert (step.time, step.start_date, step.end_date) == (
        90,
        "01/03/2027 09:30",
        "01/03/2027 09:35",
    )
    assert "; 1 (vender) 01/03/2027 09:30 - 01/03/2027 09:35" in plan.to_ipc()
    document = plan.to_dict()
    validate_document(document)
    assert document["steps"][0]["end_date"] == "01/03/2027 09:35"
    # Sin calendario, sin fechas.
    plan = solved(tienda("(between 90 and 150 (abierta))", "((vender))"))
    assert plan is not None and plan.steps[0].start_date is None


def test_maintain_at_a_moment_of_a_durative_action() -> None:
    # Mientras dura proteger, (p) no se puede borrar: quitar espera a que acabe.
    domain = """(define (domain proteccion) (:requirements :htn-expansion :durative-actions)
      (:predicates (p))
      (:durative-action proteger :parameters () :duration (= ?duration 4) :condition ()
        :effect (and (at start (:maintain (p))) (at end (not (:maintain (p))))))
      (:durative-action quitar :parameters () :duration (= ?duration 1) :condition ()
        :effect (at end (not (p)))))"""
    problem = """(define (problem uno) (:domain proteccion) (:init (p))
      (:tasks-goal :tasks [ (proteger) (quitar) ]))"""
    assert timed(solved(temporal_task(domain, problem))) == {"proteger": (0, 4), "quitar": (3, 1)}


def test_windows_with_dates() -> None:
    more = """(:customization (= :time-unit :minutes) (= :time-format "%d/%m/%Y %H:%M:%S")
                (= :time-start "01/03/2027 08:00:00"))"""
    init = """(between "01/03/2027 09:00:00" and "01/03/2027 13:00:00" and every 1200 (abierta))
              (at "02/03/2027 10:00:00" (reparto))"""
    # Abre a las 9 todos los días; el reparto llega el segundo, a las 10.
    plan = timed(solved(tienda(init, "((recibir))", more)))
    assert plan == {"recibir": (26 * 60 - 3, 3)}


@pytest.mark.parametrize(
    ("init", "tasks", "plan"),
    [
        # Lo que hace cierto una acción sigue siéndolo cuando se cierra la ventana.
        (
            "(between 2 and 6 (abierta))",
            "((esperar) (abrir) (vender))",
            {"esperar": (0, 12), "abrir": (12, None), "vender": (12, 5)},
        ),
        ("(abierta) (between 2 and 6 (abierta))", "((vender))", {"vender": (0, 5)}),
        # Una acción la cierra hasta la ventana siguiente.
        (
            "(between 0 and 10 and every 5 (abierta))",
            "((cerrar) (vender))",
            {"cerrar": (0, None), "vender": (15, 5)},
        ),
        # Lo que decide un efecto condicional, y qué método se usa con corte.
        (
            "(between 5 and 9 (abierta))",
            "((avisar) (comprobar))",
            {"avisar": (5, None), "comprobar": (5, None)},
        ),
        ("(between 5 and 9 (abierta))", "((Elegir))", {"esperar": (0, 12)}),
        ("(between 0 and 9 (abierta))", "((Elegir))", {"vender": (0, 5)}),
    ],
)
def test_windows_of_facts_that_actions_change(
    init: str, tasks: str, plan: dict[str, tuple[float, float | None]]
) -> None:
    task = tienda(init, tasks, changed=True)
    assert task.literals and not task.windows
    assert timed(solved(task)) == plan


ESQUINA = """
(define (domain esquina)
  (:requirements :htn-expansion :durative-actions :timed-initial-literals :negative-preconditions)
  (:predicates (p) (q) (r))
  (:durative-action a :parameters () :duration (= ?duration 2)
    :condition (at start CONDICIÓN) :effect (at end (r)))
  ACCIONES
  (:task nada :parameters () (:method m :precondition () :tasks ())))
"""


def esquina(
    condition: str, init: str, start: int, changed: bool, tasks: str = "{}", actions: str = ""
) -> TemporalHTNTask:
    """``a`` desde ``start``, con ``condition``. ``changed``: si hay acciones que cambian p y q, que
    entonces se despliegan."""
    if changed:
        actions += "(:action poner :parameters () :precondition () :effect (and (p) (q)))"
        actions += (
            "(:action quitar :parameters () :precondition () :effect (and (not (p)) (not (q))))"
        )
    return temporal_task(
        ESQUINA.replace("CONDICIÓN", condition).replace("ACCIONES", actions),
        f"""(define (problem x) (:domain esquina) (:customization (= :time-horizon-limit 40))
        (:init {init}) (:tasks-goal :tasks ({tasks.format(f"((>= ?start {start}) (a))")})))""",
    )


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize(
    ("condition", "init", "start", "expected"),
    [
        # Una ventana de un solo instante.
        ("(p)", "(between 5 and 5 (p))", 4, 5),
        ("(p)", "(between 5 and 5 (p))", 6, None),
        ("(p)", "(between 5 and 5 and every 3 (p))", 6, 8),
        ("(p)", "(between 5 and 5 and every 3 (p))", 33, 35),  # con más de diez literales
        ("(p)", "(between 0 and 0 (p))", 1, None),
        ("(not (p))", "(between 5 and 5 (p))", 5, 5),
        ("(not (p))", "(between 5 and 5 (p))", 6, 6),
        ("(not (p))", "(between 0 and 5 (p)) (at 5 (p))", 1, None),  # se tocan: son una
        # Una se cierra cuando se abre la otra: en ese instante, cada una vale lo que se le pide.
        ("(and (p) (q))", "(between 1 and 5 (p)) (between 5 and 9 (q))", 0, 5),
        ("(and (p) (q))", "(p) (at 5 (not (p))) (at 5 (q))", 0, 5),
        ("(and (not (p)) (not (q)))", "(between 0 and 5 (p)) (between 5 and 40 (q))", 0, 5),
        ("(and (p) (not (q)))", "(between 5 and 9 (p)) (between 5 and 40 (q))", 0, 5),
        ("(and (p) (not (q)))", "(between 0 and 5 (p)) (between 0 and 5 (q))", 1, 5),
    ],
)
def test_both_ends_of_a_window_count(
    condition: str, init: str, start: int, expected: int | None, changed: bool
) -> None:
    task = esquina(condition, init, start, changed)
    assert bool(task.literals) == changed
    assert timed(solved(task)) == (None if expected is None else {"a": (expected, 2)})


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize(
    ("init", "tasks", "times"),
    [
        # Una ventana de un instante se abre y se cierra una vez: después, la siguiente.
        ("(between 5 and 5 and every 3 (p))", "(no) (si) (otro-no) (otro-si)", (0, 5, 5, 8)),
        ("(between 5 and 5 and every 3 (p))", "(si) (no) (otro-si)", (5, 5, 8)),
        # Abierta desde el principio, no hay ningún hueco antes.
        ("(between 0 and 0 and every 4 (p))", "(no) (si)", (0, 4)),
        ("(between 0 and 0 and every 4 (p))", "(si) (no) (si)", (0, 0, 4)),
        ("(between 0 and 5 and every 3 (p))", "(no) (si)", (5, 8)),
    ],
)
def test_a_window_of_one_instant_opens_once(
    init: str, tasks: str, times: tuple[int, ...], changed: bool
) -> None:
    actions = "".join(
        f"(:action {name} :parameters () :precondition {condition} :effect (r))"
        for name, condition in (
            ("si", "(p)"),
            ("otro-si", "(p)"),
            ("no", "(not (p))"),
            ("otro-no", "(not (p))"),
        )
    )
    plan = solved(esquina("(p)", init, 0, changed, f"{tasks} {{0:.0}}", actions))
    assert plan is not None
    assert tuple(step.time for step in plan.steps) == times


def test_changes_at_one_instant_may_leave_a_doubt() -> None:
    # p y q se consultan ciertos y falsos: si se despliegan, solo se prueba un orden, y lo dice.
    def solve(init: str, changed: bool) -> SearchResult:
        actions = """(:action ver-p :parameters () :precondition (p) :effect (r))
            (:action ver-q :parameters () :precondition (q) :effect (r))"""
        both, tasks = "(and (not (p)) (not (q)))", "(ver-p) {} (ver-q)"
        task = esquina(both, init, 1, changed, tasks, actions)
        return search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))

    meeting = "(between 0 and 5 (p)) (between 5 and 40 (q))"
    assert solve(meeting, False).status is SearchStatus.SOLVED
    result = solve(meeting, True)
    assert result.status is SearchStatus.FAILED
    assert "en el instante 5 cambian a la vez (p) y (q)" in result.message
    # Si no coinciden, agotar la búsqueda sí demuestra que no hay plan.
    apart = "(between 0 and 5 (p)) (between 4 and 40 (q))"
    assert solve(apart, True).status is SearchStatus.UNSOLVABLE


def test_a_window_cut_short_leaves_a_doubt() -> None:
    late = "((vender)) ((>= ?start 5000) (vender))"
    for limit, status in (("", SearchStatus.FAILED), ("50", SearchStatus.UNSOLVABLE)):
        more = limit and f"(:customization (= :time-horizon-limit {limit}))"
        task = tienda("(between 0 and 8 and every 16 (abierta))", f"({late})", more, changed=True)
        result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
        assert result.status is status
        assert ("solo se han repetido hasta 1008" in result.message) == (not limit)


def test_few_windows_are_unfolded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(htn_windows, "UNFOLD_LIMIT", 1_000)
    # Pocas: se despliegan, y la heurística las ve.
    task = tienda("(between 10 and 20 and every 10 (abierta))", "((vender))", HORIZON_60)
    assert task.literals and not task.windows
    assert timed(solved(task)) == {"vender": (10, 5)}
    # Muchas: por intervalos.
    task = tienda("(between 0 and 1 and every 1 (abierta))", "((vender))", "")
    assert task.windows and not task.literals
    assert timed(solved(task)) is None  # no cabe en ninguna


def test_unfolded_windows_stop_at_the_horizon() -> None:
    init, tasks = "(between 0 and 8 and every 16 (abierta))", "((vender))"
    (note,) = tienda(init, tasks, changed=True).notes
    assert "hasta 1008" in note
    more = "(:customization (= :time-horizon-limit 50))"
    task = tienda(init, tasks, more, changed=True)
    assert task.notes == () and len(task.literals) == 5  # cierra 3 veces y se abre 2
    with pytest.raises(UnsupportedFeatureError, match=":time-horizon-limit"):
        more = "(:customization (= :time-horizon-limit 1000000))"
        tienda("(between 0 and 1 and every 1 (abierta))", tasks, more, changed=True)


def test_state_goal_waits_for_a_window() -> None:
    text, problem = (
        TIENDA,
        """(define (problem uno) (:domain tienda) (:init (between 20 and 30 (reparto)))
             (:tasks-goal :tasks ((esperar))) (:goal (reparto)))""",
    )
    # El plan acaba con su red, y el objetivo se mira entonces: esperar acaba cuando se abre la
    # ventana (antes acababa en 12, fuera de ella, con el reparto del literal de después).
    plan = solved(temporal_task(text, problem))
    assert timed(plan) == {"esperar": (8, 12)} and plan is not None and plan.makespan == 20


# --- La separación: HPDL+ y --separation ------------------------------------------------------

#: HPDL+ sin procesos, que va al motor temporal: ``llenar`` tiene un efecto continuo.
SEPARA = """
(define (domain separa)
  (:requirements :typing :fluents :durative-actions :htn-expansion :negative-preconditions
    :timed-initial-literals)
  (:predicates (pa) (pb) (pc) (w))
  (:functions (nivel) (m))
  (:durative-action llenar :parameters () :duration (= ?duration 2) :condition ()
    :effect (and (at end (pa)) (increase (nivel) (* #t 1))))
  (:action uno :parameters () :precondition () :effect (pb))
  (:action dos :parameters () :precondition () :effect (pc))
  (:action usa :parameters () :precondition (pa) :effect (pb))
  (:task Despues :parameters () (:method m :precondition () :tasks ((uno)))))
"""


def separa(tasks: str, init: str = "", goal: str = "") -> tuple[Plan, str]:
    """El plan de una red en :data:`SEPARA` y el texto de su problema."""
    problem = (
        f"(define (problem p) (:domain separa) (:init (= (nivel) 0) (= (m) 0) {init})"
        f" (:tasks-goal :tasks {tasks}) {goal})"
    )
    task = temporal_task(SEPARA, problem)
    assert task.plus and task.epsilon == pytest.approx(0.01)
    plan = solved(task)
    assert plan is not None
    return plan, problem


def assert_hpdl_plus(plan: Plan, problem: str, domain: str = SEPARA) -> None:
    """El comprobador de HPDL+ del catálogo acepta el plan, con VAL (S0 a S5)."""
    found = check_hierarchy(domain, problem, plan.to_ipc(), observe=True)
    assert found.verdict == "valid", (found.problems, found.unchecked)


def test_in_hpdl_plus_a_method_goes_after_what_changes_something() -> None:
    # En [ ], lo segundo va detrás del inicio de lo primero, y con ε si cambia algo; un método,
    # también (en generator-linear, el método de Repostar iba en el instante del inicio de
    # generate). Y nunca dos pasos que cambian algo a la vez.
    plan, problem = separa("[ (llenar) (Despues) ]")
    steps = cast(dict[str, tuple[float, float | None]], timed(plan))
    method = cast(Instants, plan.instants).methods[2]
    assert method >= 0.01 and steps["uno"][0] >= method and steps["llenar"][0] == 0
    assert_hpdl_plus(plan, problem)
    plan, problem = separa("< (uno) (dos) >")
    times = sorted(t for t, _ in cast(dict[str, tuple[float, None]], timed(plan)).values())
    assert times == [0, 0.01]
    assert_hpdl_plus(plan, problem)


def test_in_hpdl_plus_an_immediate_task_goes_epsilon_after() -> None:
    # usa depende de llenar: va ε después de su fin, y como mucho ε por ser inmediata. Antes, la
    # cota de la ! era 0 y no había plan.
    plan, problem = separa("((llenar) !(usa) (dos))")
    assert timed(plan) == {"llenar": (0, 2), "usa": (2.01, None), "dos": (2.02, None)}
    assert_hpdl_plus(plan, problem)


def test_in_hpdl_plus_an_inline_that_changes_what_nobody_reads_leaves_epsilon() -> None:
    plan, problem = separa("((uno) (:inline () (assign (m) 3)) (dos))")
    assert timed(plan) == {"uno": (0, None), "dos": (0.02, None)}
    assert cast(Instants, plan.instants).inlines == {2: 0.01}
    assert_hpdl_plus(plan, problem)


def test_the_plan_gives_the_subtasks_in_the_written_order() -> None:
    # < > guarda sus elementos en un orden canónico, pero el plan los da en el escrito: si no,
    # dos tareas iguales con restricciones distintas se emparejan mal al comprobarlo.
    plan, problem = separa("< !(Despues) ((= ?start 6) (Despues)) >")
    tree = cast(Decomposition, plan.decomposition)
    methods = cast(Instants, plan.instants).methods
    assert [methods[ident] for ident in tree.root] == [0, 6]
    assert_hpdl_plus(plan, problem)


def test_the_plan_ends_with_its_network_and_the_goal_is_seen_then() -> None:
    # El objetivo lo da un literal temporizado en 5: lo último de la red no va antes, porque el
    # plan acaba con ella (antes, uno iba en 0 y el estado final tenía (w), pero el plan no).
    plan, problem = separa("((uno))", "(at 5 (w))", "(:goal (w))")
    assert timed(plan) == {"uno": (5, None)} and plan.makespan == 5
    assert_hpdl_plus(plan, problem)
    # Con una inline que espera al final, el plan acaba con ella.
    plan, problem = separa("((uno) (:inline (w) ()))", "(at 5 (w))", "(:goal (w))")
    assert timed(plan) == {"uno": (0, None)} and plan.makespan == 5.01
    assert_hpdl_plus(plan, problem)


def test_a_separation_without_continuous_effects() -> None:
    # HPDL sin efectos continuos va sin separación, como SIADEX; con ella, como en PDDL 2.1.
    problem = "(define (problem uno) (:domain taller) (:init) (:tasks-goal :tasks ((a) (tras-a))))"
    task = temporal_task(TALLER, problem)
    assert not task.plus and task.epsilon == 0
    assert timed(solved(task)) == {"a": (0, 5), "tras-a": (5, 5)}
    task = temporal_task(TALLER, problem, separation=0.01)
    assert not task.plus and task.epsilon == pytest.approx(0.01)
    assert timed(solved(task)) == {"a": (0, 5), "tras-a": (5.01, 5)}
    with pytest.raises(ValueError, match="separación"):
        temporal_task(TALLER, problem, separation=-1)


def test_with_a_separation_val_accepts_the_plans() -> None:
    # En klimax/transport (HDDL 2.1, traducido), VAL rechaza el plan sin separación: una acción
    # empieza en el instante en que acaba la que consigue su condición.
    domain_text, problem_text = translated_problem("klimax/transport", "p01")
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    config = [PRESETS["gbfs-tff-pref-tb"]]
    for separation, valid in ((0.0, False), (0.01, True)):
        result = solve(domain, problem, config, time_limit=60, separation=separation)
        assert result.plan is not None, result.search.message
        found = validate_hpdl(result.plan.to_ipc(), domain_text, problem_text)
        assert found.valid is valid, found.message


# --- Al azar, contra el comprobador y el oráculo -------------------------------------------------


def _literal(r: random.Random, negated: float = 0.35, facts: str = "fgh") -> str:
    atom = f"({r.choice(facts)})"
    return f"(not {atom})" if r.random() < negated else atom


def _constraint(r: random.Random) -> str:
    variable = r.choice(["?start", "?end", "?end", "?duration", "?duration"])
    return f"({r.choice(['=', '<=', '<=', '>='])} {variable} {r.choice([2, 3, 4, 5, 6])})"


def _change(r: random.Random, fact: str) -> str:
    """Una ventana, quizá periódica, o un literal temporizado de ``fact``."""
    start = r.randint(0, 6)
    if r.random() < 0.3:
        # En instantes impares se hace cierto y en pares falso: nunca las dos cosas a la vez.
        added = r.random() < 0.6
        literal = f"({fact})" if added else f"(not ({fact}))"
        return f"(at {2 * (start // 2) + (1 if added else 2)} {literal})"
    every = f" and every {r.randint(1, 4)}" if r.random() < 0.4 else ""
    return f"(between {start} and {start + r.randint(0, 5)}{every} ({fact}))"


def _stored(r: random.Random) -> str:
    point = r.choice(["?start", "?start", "?end"])
    if r.random() < 0.2:
        point = f"({r.choice('+-')} {point} {r.choice([1, 2])})"
    return f"(assign ({r.choice('mn')}) {point})"


def _relative(r: random.Random) -> str:
    value = f"({r.choice('mn')})"
    if r.random() < 0.4:
        value = f"({r.choice('+-')} {value} {r.choice([1, 2])})"
    comparator, point = r.choice(["=", "<=", ">=", ">=", ">="]), r.choice(["start", "start", "end"])
    found = f"({comparator} ?{point} {value})"
    return f"(and {found} {_constraint(r)})" if r.random() < 0.2 else found


def random_problem(
    seed: int,
    brackets: list[str],
    timed: bool = False,
    windows: bool = False,
    points: bool = False,
) -> tuple[str, str]:
    """Un dominio con tres acciones durativas, una sin duración y dos tareas compuestas. Con
    ``timed``, las redes llevan restricciones de tiempo y tareas inmediatas. Con ``windows``, hay
    hechos que cambian con el tiempo: ``w``, solo con él, y ``v``, también las acciones. Con
    ``points``, las acciones y algunas inlines guardan instantes en ``m`` y ``n``, y las
    restricciones los usan."""
    r = random.Random(seed)
    read, written = ("fgwwv", "fghv") if windows else ("fgh", "fgh")
    parts = []
    for i in range(3):
        conditions = " ".join(
            f"({r.choice(['at start', 'over all', 'at end'])} {_literal(r, facts=read)})"
            for _ in range(r.choice([0, 1, 1, 2]))
        )
        effects = " ".join(
            f"({r.choice(['at start', 'at end', 'at end'])} {_literal(r, 0.45, written)})"
            for _ in range(r.choice([1, 2, 2]))
        )
        if points and r.random() < 0.7:
            effects += f" ({r.choice(['at start', 'at end'])} {_stored(r)})"
        parts.append(
            f"(:durative-action d{i} :parameters () :duration (= ?duration {r.choice([1, 2, 3])})"
            f" :condition (and {conditions}) :effect (and {effects}))"
        )
    condition = _literal(r, facts=read) if r.random() < 0.5 else "()"
    effect = _literal(r, facts=written)
    if points and r.random() < 0.5:
        effect = f"(and {effect} {_stored(r)})"
    parts.append(f"(:action x :parameters () :precondition {condition} :effect {effect})")

    def network(pool: list[str], size: int) -> str:
        block = r.choice(brackets)
        items = []
        for _ in range(size):
            item = f"({r.choice(pool)})"
            if points and r.random() < 0.3:
                item = f"({_relative(r)} {item})"
            elif timed and r.random() < 0.25:
                item = f"!{item}"
            elif timed and r.random() < 0.35:
                item = f"({_constraint(r)} {item})"
            items.append(item)
        if timed and r.random() < 0.15:
            items.insert(0, _constraint(r))
        if points and r.random() < 0.3:
            first = int(items[0].startswith(("(=", "(<", "(>")))  # la del bloque va la primera
            items.insert(r.randint(first, len(items)), f"(:inline () {_stored(r)})")
        return f"{block[0]} {' '.join(items)} {block[1]}"

    def condition_of_method() -> str:
        return _literal(r, facts=read) if r.random() < 0.6 else "()"

    for t in range(2):
        methods = " ".join(
            f"(:method m{t}{j} :precondition {condition_of_method()}"
            f" :tasks {network(['d0', 'd1', 'd2', 'x'], r.choice([1, 2, 2]))})"
            for j in range(r.choice([1, 2]))
        )
        parts.append(f"(:task t{t} :parameters () {methods})")
    goal = network(["t0", "t1", "t0", "d0", "d1"], 2)
    init = " ".join(f"({f})" for f in "fgh" if r.random() < 0.5)
    if points:
        init += "".join(f" (= ({f}) {r.randint(0, 3)})" for f in "mn" if r.random() < 0.8)
    goal = f"(:tasks-goal :tasks {goal})"
    limit = "(:customization (= :time-horizon-limit 60))" if windows else ""
    if windows:
        init += " " + " ".join(_change(r, fact) for fact in "wwv" if r.random() < 0.8)
        if r.random() < 0.15:
            goal += f" (:goal {_literal(r, facts='wv')})"
    predicates = " ".join(f"({f})" for f in "fgh" + ("wv" if windows else ""))
    domain = (
        "(define (domain azar) (:requirements :htn-expansion :durative-actions"
        f" :timed-initial-literals :negative-preconditions{' :fluents' if points else ''})"
        f" (:predicates {predicates}){' (:functions (m) (n))' if points else ''}"
        f" {' '.join(parts)})"
    )
    return domain, f"(define (problem p) (:domain azar) {limit} (:init {init}) {goal})"


def checked(domain_text: str, problem_text: str, plan: Plan, written: bool = False) -> bool:
    """Si el comprobador independiente acepta el plan: buscando los instantes de los métodos, de
    los fines de las tareas compuestas y de las inlines o, con ``written``, con los que escribe el
    plan."""
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(parse_hpdl(problem_text), domain)
    tree = plan.decomposition
    assert tree is not None
    steps = [
        Step(ident, fold(s.name), tuple(map(fold, s.args)), s.time or 0.0, s.duration)
        for ident, s in zip(tree.actions, plan.steps, strict=True)
    ]
    nodes = [
        Node(n.ident, fold(n.name), tuple(map(fold, n.args)), fold(n.method), n.subtasks)
        for n in tree.tasks
    ]
    assert plan.makespan is not None
    instants = None
    if written:
        assert plan.instants is not None, "el plan no escribe sus instantes"
        instants = Written(
            plan.instants.methods,
            plan.instants.ends,
            {
                (-1 if i.parent is None else i.parent, i.position): plan.instants.inlines[i.ident]
                for i in tree.inlines
            },
        )
    checker = Checker(domain, problem, plan.makespan + 20)
    return checker.check(steps, nodes, tree.root, instants)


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
            assert plan.makespan >= best and checked(*texts, plan, written=True), seed
            found += 1
    assert found > 5


@pytest.mark.parametrize("windows", [False, True])
def test_random_constraints_and_immediate_tasks(windows: bool) -> None:
    found = 0
    for seed in range(40):
        texts = random_problem(seed, ["()", "<>"], not windows or seed % 2 == 0, windows)
        domain = load_domain(parse_hpdl(texts[0]))
        best = best_makespan(domain, load_problem(parse_hpdl(texts[1]), domain), 7)
        plan = solved(temporal_task(*texts))
        if plan is None:
            assert best is None, seed
            continue
        assert plan.makespan is not None and checked(*texts, plan, written=True), seed
        assert best is None or plan.makespan >= best, seed
        found += 1
    assert found > 5


@pytest.mark.parametrize(
    ("timed_networks", "windows"), [(False, False), (True, False), (True, True)]
)
def test_random_plans_with_overlapping_blocks_are_valid(
    timed_networks: bool, windows: bool
) -> None:
    found = 0
    for seed in range(120):
        texts = random_problem(seed, ["()", "<>", "[]", "[]"], timed_networks, windows)
        plan = solved(temporal_task(*texts))
        if plan is not None:
            assert checked(*texts, plan), seed
            found += 1
    assert found > 20


def with_continuous_effects(texts: tuple[str, str]) -> tuple[str, str]:
    """El mismo problema en HPDL+: ``d0`` aumenta ``(c)`` de forma continua."""
    domain, problem = texts
    domain = domain.replace(":negative-preconditions", ":negative-preconditions :fluents", 1)
    if "(:functions (m) (n))" in domain:
        domain = domain.replace("(:functions (m) (n))", "(:functions (m) (n) (c))", 1)
    else:
        end = domain.index("))", domain.index("(:predicates ")) + 2  # (:predicates (f) … (h))
        domain = f"{domain[:end]} (:functions (c)){domain[end:]}"
    head = "(:durative-action d0 "
    start = domain.index(":effect (and ", domain.index(head)) + len(":effect (and ")
    domain = f"{domain[:start]}(increase (c) (* #t 1)) {domain[start:]}"
    return domain, problem.replace("(:init ", "(:init (= (c) 0) ", 1)


@pytest.mark.parametrize(
    ("brackets", "timed_networks", "windows"),
    [
        (["()", "<>"], False, False),
        (["()", "<>"], True, False),
        (["()", "<>"], True, True),
        (["()", "<>", "[]", "[]"], False, False),
        (["()", "<>", "[]", "[]"], True, False),
    ],
    ids=["orden", "restricciones", "ventanas", "solapes", "solapes y restricciones"],
)
def test_random_hpdl_plus_plans_pass_the_catalog_checker(
    brackets: list[str], timed_networks: bool, windows: bool
) -> None:
    # Con un efecto continuo, es HPDL+: el comprobador del catálogo (S0, S1 y S3, con los
    # instantes que escribe el plan) no encuentra nada mal. Comparte con el planificador la
    # semántica, pero no el código: ni el lector ni la idea de qué cambia algo.
    found = 0
    for seed in range(150):
        texts = with_continuous_effects(random_problem(seed, brackets, timed_networks, windows))
        task = temporal_task(*texts)
        assert task.plus, seed
        plan = solved(task)
        if plan is None:
            continue
        result = check_hierarchy(*texts, plan.to_ipc())
        assert result.conditions["S0"] == "valid", (seed, result.problems)
        assert result.verdict != "invalid", (seed, result.problems)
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
