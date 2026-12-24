"""Instantes guardados en funciones (``(assign (f) ?start)``) y restricciones que los usan."""

import pickle

import pytest

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn_points import located, stored_points
from pyplanner.grounding.numeric import Const, Op, Var
from pyplanner.grounding.temporal import TemporalState
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.plan import Plan
from pyplanner.search.config import PRESETS, SearchConfig
from pyplanner.search.engine import search
from pyplanner.search.result import SearchStatus
from tests.htn_time import best_makespan
from tests.test_htn_temporal import checked, random_problem, solved, temporal_task, timed

PUNTOS = """
(define (domain puntos)
  (:requirements :typing :htn-expansion :durative-actions :fluents :timed-initial-literals
    :negative-preconditions)
  (:types pieza)
  (:constants a b - pieza)
  (:predicates (abierto) (cerca) (hecho ?p - pieza) (visto))
  (:functions (inicio ?p - pieza) (fin ?p - pieza) (otro) (margen))
  (:durative-action hacer :parameters (?p - pieza) :duration (= ?duration 5)
    :condition (at start (abierto))
    :effect (and (at start (assign (inicio ?p) ?start)) (at start (assign (fin ?p) ?end))
                 (at end (hecho ?p))))
  (:durative-action alargar :parameters (?p - pieza)
    :duration (and (>= ?duration 3) (<= ?duration 9))
    :condition () :effect (at start (assign (fin ?p) ?end)))
  (:durative-action ver :parameters () :duration (= ?duration 2)
    :condition () :effect (at end (visto)))
  (:durative-action mirar :parameters () :duration (= ?duration 1)
    :condition (at start (cerca)) :effect (at end (visto)))
  (:action marcar :parameters () :precondition () :effect (assign (otro) (+ ?start 1)))
  (:action mover :parameters () :precondition () :effect (increase (otro) 3))
  (:task Todo :parameters (?p - pieza)
    (:method m :precondition ()
      :tasks ((:inline () (and (assign (inicio ?p) ?start) (assign (otro) ?end)))
              (mirar) (hacer ?p))))
  (:task Copiar :parameters (?p - pieza)
    (:method m :precondition ()
      :tasks ((:inline () (assign (otro) (- (fin ?p) (margen))))))))
"""


def puntos(tasks: str, init: str = "", text: str = PUNTOS) -> tuple[str, str]:
    return (
        text,
        f"""
(define (problem uno) (:domain puntos)
  (:init (= (margen) 2) (between 20 and 100 (abierto)) (between 10 and 90 (cerca)) {init})
  (:tasks-goal :tasks {tasks}))""",
    )


@pytest.mark.parametrize(
    ("tasks", "plan"),
    [
        # Una referencia, no un valor: hacer se retrasa hasta que abre, y ver con él.
        ("[ (hacer a) ((= ?start (inicio a)) (ver)) ]", {"hacer a": (20, 5), "ver": (20, 2)}),
        ("[ (hacer a) ((= ?start (+ (inicio a) 3)) (ver)) ]", {"hacer a": (20, 5), "ver": (23, 2)}),
        # También si lo retrasa algo que viene después.
        (
            "[ (hacer a) ((= ?start (inicio a)) (ver)) ((and (= ?start (inicio a)) (>= ?start 30))"
            " (mirar)) ]",
            {"hacer a": (30, 5), "ver": (30, 2), "mirar": (30, 1)},
        ),
        # Lo que se refiere a un instante puede ir antes que él.
        ("[ (hacer a) ((<= ?start (inicio a)) (ver)) ]", {"ver": (0, 2), "hacer a": (20, 5)}),
        ("[ (hacer a) ((= ?end (inicio a)) (ver)) ]", {"ver": (18, 2), "hacer a": (20, 5)}),
        # El fin, guardado al empezar: todavía no ha llegado, y puede no saberse cuándo será.
        ("[ (hacer a) ((= ?start (fin a)) (ver)) ]", {"hacer a": (20, 5), "ver": (25, 2)}),
        ("[ (hacer a) ((= ?end (fin a)) (ver)) ]", {"hacer a": (20, 5), "ver": (23, 2)}),
        ("[ (alargar a) ((= ?start (- (fin a) 8)) (ver)) ]", {"alargar a": (0, 8), "ver": (0, 2)}),
        ("[ (alargar a) ((>= ?start (- (fin a) 2)) (ver)) ]", {"alargar a": (0, 3), "ver": (1, 2)}),
        ("[ ((= ?start 0) (alargar a)) ((= ?start (- (fin a) 10)) (ver)) ]", None),
        # Con otras funciones, copiado y desplazado.
        (
            "[ (hacer a) ((= ?end (+ (fin a) (margen))) (ver)) ]",
            {"hacer a": (20, 5), "ver": (25, 2)},
        ),
        (
            "[ ( (hacer a) (Copiar a) ) ((= ?start (otro)) (ver)) ]",
            {"hacer a": (20, 5), "ver": (23, 2)},
        ),
        ("( (marcar) ((= ?start (otro)) (ver)) )", {"marcar": (0, None), "ver": (1, 2)}),
        (
            "( (marcar) (mover) ((= ?start (otro)) (ver)) )",
            {"marcar": (0, None), "mover": (0, None), "ver": (4, 2)},
        ),
        # Vale la última asignación.
        (
            "( (hacer a) (alargar a) ((= ?start (fin a)) (ver)) )",
            {"hacer a": (20, 5), "alargar a": (25, 3), "ver": (28, 2)},
        ),
        # Una inline guarda los instantes de la tarea que la contiene.
        (
            "[ (Todo a) ((= ?end (otro)) (ver)) ]",
            {"mirar": (10, 1), "hacer a": (20, 5), "ver": (23, 2)},
        ),
        # Dos tareas compuestas que acaban a la vez: se alarga la que hace falta.
        (
            "[ (Todo a) ((= ?end (+ (otro) 4)) (Copiar a)) ((>= ?start (- (otro) 1)) (ver)) ]",
            {"mirar": (10, 1), "hacer a": (20, 5), "ver": (22, 2)},
        ),
        # La red objetivo empieza y acaba con el plan.
        (
            "( (:inline () (assign (otro) ?end)) (ver) ((= ?end (otro)) (alargar a)) )",
            {"ver": (0, 2), "alargar a": (2, 3)},
        ),
        ("( (:inline () (assign (otro) ?start)) ((= ?start (otro)) (mirar)) )", None),
        # Sin valor, la tarea no se puede hacer.
        ("( ((>= ?start (otro)) (ver)) )", None),
    ],
)
def test_constraints_on_stored_points(
    tasks: str, plan: dict[str, tuple[float, float | None]] | None
) -> None:
    texts = puntos(tasks)
    found = solved(temporal_task(*texts))
    assert timed(found) == plan
    if found is not None and not any(name in tasks for name in ("Copiar", "mover")):
        assert checked(*texts, found)  # no sabe de instantes copiados ni desplazados


@pytest.mark.parametrize("preset", ["gbfs-tff-pref-tb", "gbfs-goalcount-rnd"])
def test_the_decomposition_follows_the_search(preset: str) -> None:
    # (a) cabe en dos sitios del bloque: el plan tiene que numerarlos como la búsqueda, también
    # cuando una inline guarda el fin de una de las tareas.
    texts = (
        """(define (domain sitios)
          (:requirements :htn-expansion :durative-actions :fluents)
          (:predicates (g) (h)) (:functions (m) (n))
          (:durative-action a :parameters () :duration (= ?duration 1) :condition ()
            :effect (and (at start (h)) (at start (assign (n) ?start))))
          (:durative-action b :parameters () :duration (= ?duration 2) :condition ()
            :effect (at end (assign (n) ?end)))
          (:action x :parameters () :precondition () :effect (g))
          (:task t0 :parameters () (:method m0 :precondition ()
            :tasks < ((= ?end (m)) (x)) ((>= ?end 5) (a)) >))
          (:task t1 :parameters () (:method m1 :precondition (g)
            :tasks (((and (<= ?start (m)) (<= ?duration 6)) (a)) ((<= ?start (+ (n) 1)) (b))
                    (:inline () (assign (n) ?end))))))""",
        """(define (problem uno) (:domain sitios) (:init (= (m) 3) (= (n) 2))
          (:tasks-goal :tasks < ((<= ?duration 6) (t0)) (t1) >))""",
    )
    task = temporal_task(*texts)
    result = search(task, PRESETS[preset])
    assert result.plan is not None
    assert checked(*texts, Plan.from_indices(task, result.plan))


def test_an_effect_that_changes_nothing_does_not_delay_who_reads_it() -> None:
    # dar guarda su inicio al acabar y vuelve a hacer cierto (h), que ya lo era: usar, que lee los
    # dos, puede ir antes en el tiempo.
    texts = (
        """(define (domain repetir)
          (:requirements :htn-expansion :durative-actions :fluents)
          (:predicates (h) (z)) (:functions (n))
          (:durative-action dar :parameters () :duration (= ?duration 3) :condition ()
            :effect (and (at end (h)) (at end (assign (n) ?start))))
          (:durative-action usar :parameters () :duration (= ?duration 1) :condition (at start (h))
            :effect (at end (z))))""",
        """(define (problem uno) (:domain repetir) (:init (h))
          (:tasks-goal :tasks < (dar) ((= ?end (- (n) 1)) (usar)) >))""",
    )
    found = solved(temporal_task(*texts))
    assert timed(found) == {"dar": (2, 3), "usar": (0, 1)}
    assert found is not None and checked(*texts, found)


def test_the_initial_value_is_an_instant() -> None:
    texts = puntos("( ((= ?start (otro)) (ver)) )", "(= (otro) 7)")
    assert timed(solved(temporal_task(*texts))) == {"ver": (7, 2)}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        # Un instante no es un número que se pueda consultar.
        (":condition (at start (cerca))", ":condition (at start (< (inicio a) 5))", "consultar"),
        ("(= ?duration 1)", "(= ?duration (otro))", "consultar"),
        ("(increase (otro) 3)", "(scale-up (otro) 3)", "guarda un instante"),
        ("(increase (otro) 3)", "(assign (otro) (* 2 ?start))", "más o menos un número"),
        ("(increase (otro) 3)", "(assign (otro) (- (fin a) (inicio a)))", "más o menos un número"),
        ("(increase (otro) 3)", "(when (visto) (assign (otro) ?start))", "dentro de un when"),
        # Fuera de un efecto y de una restricción.
        ("(increase (otro) 3)", "(when (< ?start 3) (visto))", "fuera de una restricción"),
    ],
)
def test_where_a_stored_point_cannot_go(old: str, new: str, message: str) -> None:
    assert old in PUNTOS
    text = PUNTOS.replace(old, new).replace(":typing", ":typing :conditional-effects")
    with pytest.raises(UnsupportedFeatureError, match=message):
        temporal_task(*puntos("( (ver) )", text=text))


@pytest.mark.parametrize(
    "constraint", ["(= ?duration (inicio a))", "(>= ?start (- (fin a) (inicio a)))"]
)
def test_only_the_ends_of_a_task_are_compared_with_a_point(constraint: str) -> None:
    with pytest.raises(UnsupportedFeatureError, match=r"solo se puede limitar \?start o \?end"):
        temporal_task(*puntos(f"[ (hacer a) ({constraint} (ver)) ]"))


def test_domains_without_points_are_not_changed() -> None:
    text = PUNTOS
    for effect in ("(at start (assign (inicio ?p) ?start))", "(at start (assign (fin ?p) ?end))"):
        text = text.replace(effect, "")
    domain = load_domain(parse_hpdl("(define (domain d) (:requirements :htn-expansion))"))
    problem = load_problem(
        parse_hpdl("(define (problem p) (:domain d) (:init) (:tasks-goal :tasks ()))"), domain
    )
    same, again, stored = stored_points(domain, problem)
    assert same is domain and again is problem and not stored


def test_located() -> None:
    points = {1: (4, 2.0)}
    assert located(Op("+", (Var(1), Var(0))), (3.0, None), points) == (4, 5.0)
    assert located(Op("-", (Var(1), Const(1.0))), (None, None), points) == (4, 1.0)
    assert located(Var(0), (3.0, None), points) == (0, 3.0)
    assert located(Op("+", (Var(1), Var(0))), (None, None), points) is None


def test_points_survive_pickling() -> None:
    # El portfolio pasa la tarea a otros procesos.
    task = pickle.loads(pickle.dumps(temporal_task(*puntos("[ (Todo a) (ver) ]"))))
    assert isinstance(task.init, TemporalState)
    assert search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd")).status is SearchStatus.SOLVED


@pytest.mark.parametrize("timed_networks", [False, True])
def test_random_stored_points(timed_networks: bool) -> None:
    found = 0
    for seed in range(60, 75 if timed_networks else 100):
        texts = random_problem(seed, ["()", "<>"], timed_networks, False, True)
        plan = solved(temporal_task(*texts))
        domain = load_domain(parse_hpdl(texts[0]))
        best = best_makespan(domain, load_problem(parse_hpdl(texts[1]), domain), 4)
        if plan is None:
            assert best is None, (seed, best)
        else:
            assert checked(*texts, plan, written=True), (seed, plan.to_ipc())
            found += 1
    assert found > 2
    for seed in range(400):
        texts = random_problem(seed, ["()", "<>", "[]", "[]"], timed_networks, False, True)
        plan = solved(temporal_task(*texts))
        assert plan is None or checked(*texts, plan, written=True), (seed, plan.to_ipc())
