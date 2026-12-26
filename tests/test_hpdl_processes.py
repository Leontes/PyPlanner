"""Procesos y eventos de PDDL+ en HPDL: se leen, se comprueban y la búsqueda jerárquica los
resuelve con el tiempo discretizado, también con el tiempo de HPDL (en el reloj)."""

import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from pyplanner.cli import main
from pyplanner.errors import SemanticError, UndeclaredRequirementError, UnsupportedFeatureError
from pyplanner.frontend import read_domain, read_problem
from pyplanner.grounding.discrete import ACTION_COST
from pyplanner.grounding.htn import ground_htn
from pyplanner.grounding.htn_discrete import DiscreteHTNTask
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.grounding.htn_temporal import TemporalHTNTask
from pyplanner.grounding.task import State
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import ContinuousEffect, Domain, Problem
from pyplanner.pddl import parse_pddl
from pyplanner.plan import Plan
from pyplanner.planner import PlanningResult, solve
from pyplanner.schema import SCHEMA_VERSION, validate_document
from pyplanner.search.anytime import path_cost
from pyplanner.search.config import PRESETS
from pyplanner.search.engine import planned_task, search
from pyplanner.search.result import SearchStatus
from tests.catalog import (
    VALIDATE,
    base_of,
    catalog,
    catalog_task,
    check_hierarchy,
    translated_problem,
    validate_primitive,
)
from tests.htn_clock import check_times, grid_plan, random_clock_problem

# La bañera (el ejemplo de OCLplus), con una cocina para las durativas.
BANERA = """
(define (domain banera)
  (:requirements :typing :fluents :htn-expansion :durative-actions :time
    :negative-preconditions)
  (:predicates (abierto) (lleno) (servido))
  (:functions (nivel) (temp) (inicio))
  (:process llenar :parameters () :precondition (abierto)
    :effect (increase (nivel) (* #t 1)))
  (:event rebosa :parameters () :precondition (and (abierto) (>= (nivel) 8))
    :effect (and (not (abierto)) (lleno)))
  (:process enfriar :parameters () :precondition (> (temp) 20)
    :effect (decrease (temp) (* #t 1)))
  (:action abrir :parameters () :precondition (not (abierto)) :effect (abierto))
  (:action cerrar :parameters () :precondition (abierto) :effect (not (abierto)))
  (:durative-action calentar :parameters () :duration (= ?duration 10)
    :condition () :effect (increase (temp) (* #t 3)))
  (:action servir :parameters () :precondition () :effect (servido))
  TAREAS)
"""

TAREAS = """(:task Rellenar :parameters ()
    (:method m :precondition () :tasks ((abrir) (:inline (>= (nivel) 5) ()) (cerrar))))"""

PROBLEMA = """
(define (problem uno) (:domain banera)
  (:init (= (nivel) 0) (= (temp) 20) (= (inicio) 0))
  (:tasks-goal :tasks ((Rellenar))))
"""


def banera(text: str = BANERA, tareas: str = TAREAS) -> Domain:
    return load_domain(parse_hpdl(text.replace("TAREAS", tareas)))


def test_reading_processes_and_events() -> None:
    document = parse_hpdl(BANERA.replace("TAREAS", TAREAS))
    assert [p["name"] for p in document["processes"]] == ["llenar", "enfriar"]
    assert [e["name"] for e in document["events"]] == ["rebosa"]
    domain = banera()
    assert [p.name for p in domain.processes] == ["llenar", "enfriar"]
    assert [e.name for e in domain.events] == ["rebosa"]
    assert isinstance(domain.processes[0].effect, ContinuousEffect)
    assert str(domain.processes[1].effect) == "(decrease (temp) (* #t 1))"
    load_problem(parse_hpdl(PROBLEMA), domain)


def test_the_same_as_in_pddl() -> None:
    # Sin las tareas y con los requisitos de PDDL, el mismo texto es PDDL+: los procesos y los
    # eventos se cargan igual.
    pddl = (
        BANERA.replace("TAREAS", "")
        .replace(":fluents :htn-expansion", ":numeric-fluents")
        .replace(":time", ":time :continuous-effects")
    )
    reference = load_domain(parse_pddl(pddl))
    domain = banera()
    assert domain.processes == reference.processes
    assert domain.events == reference.events
    assert domain.durative_actions == reference.durative_actions


def test_they_need_time() -> None:
    with pytest.raises(UndeclaredRequirementError, match="un proceso necesita declarar.*:time"):
        banera(BANERA.replace(":time", ""))


def test_an_event_alone_needs_time() -> None:
    text = re.sub(r"\(:process .*?#t 1\)\)\)", "", BANERA.replace(":time", ""), flags=re.S)
    assert ":process" not in text
    with pytest.raises(UndeclaredRequirementError, match="un evento necesita declarar.*:time"):
        banera(text)


def test_continuous_effects_requirement() -> None:
    # Se admite (lo traen los dominios de PDDL+), pero no se exige en las durativas.
    assert banera(BANERA.replace(":time", ":time :continuous-effects")).processes
    durativa = re.sub(r"\(:(process|event) .*?\)\)\)", "", BANERA, flags=re.S)
    assert ":process" not in durativa and ":event" not in durativa
    assert banera(durativa.replace(":time", "")).durative_actions


@pytest.mark.parametrize(
    ("precondition", "what"),
    [
        ("(! (abierto))", "el corte"),
        ("(:sortby ?x :asc (abierto))", ":sortby"),
        ("(and (bind ?v (nivel)) (> ?v 3))", "bind"),
        ('(and (:print "hola") (abierto))', ":print"),
    ],
)
def test_no_search_control_in_processes(precondition: str, what: str) -> None:
    text = BANERA.replace(
        "(:process llenar :parameters () :precondition (abierto)",
        f"(:process llenar :parameters () :precondition {precondition}",
    )
    with pytest.raises(SemanticError, match=f"{re.escape(what)} no tiene sentido en un proceso"):
        banera(text)


def test_no_search_control_in_events() -> None:
    text = BANERA.replace(
        ":effect (and (not (abierto)) (lleno)))",
        ":effect (and (not (abierto)) (:maintain (lleno))))",
    )
    with pytest.raises(SemanticError, match=":maintain no tiene sentido en un evento"):
        banera(text)


def test_processes_are_not_tasks() -> None:
    # Un nombre se declara una vez: una tarea no se puede llamar como un proceso.
    with pytest.raises(SemanticError, match="ya se ha definido previamente como proceso"):
        banera(tareas=TAREAS.replace("Rellenar", "llenar"))
    # Y una red no puede llamar a un proceso como si fuera una tarea.
    with pytest.raises(SemanticError, match="llenar"):
        banera(tareas=TAREAS.replace("((abrir) (:inline", "((llenar) (:inline"))


# --- Resolver: la semántica de privado (los ejemplos de la bañera) ------------------------------

VIGILAR = "(:task Vigilar :parameters () (:method bajo :precondition (< (nivel) 3) :tasks ()))"


def resuelve(
    red: str,
    tareas: str = "",
    init: str = "",
    goal: str = "",
    texto: str = BANERA,
    improve: bool = False,
) -> Plan | None:
    if "(at " in init or "between" in init:
        texto = texto.replace(":time", ":time :timed-initial-literals")
    domain = banera(texto, tareas)
    nivel = "" if "(nivel)" in init else "(= (nivel) 0)"  # 0, salvo que el ejemplo diga otro
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain banera)"
            f" (:init {nivel} (= (temp) 20) (= (inicio) 0) {init})"
            f" (:tasks-goal :tasks {red}) {goal})"
        ),
        domain,
    )
    config = [PRESETS["gbfs-tff-pref-tb"]]
    return solve(domain, problem, config, time_limit=2 if improve else 60, improve=improve).plan


def pasos(plan: Plan | None) -> list[tuple[float, str, float | None]] | None:
    if plan is None:
        return None
    return [(cast(float, s.time), " ".join((s.name, *s.args)), s.duration) for s in plan.steps]


@pytest.mark.parametrize(
    ("red", "tareas", "init", "goal", "plan"),
    [
        # Esperar a una condición es una inline: tras abrir, la espera salta al instante 5.
        (
            "((abrir) (:inline (>= (nivel) 5) ()) (cerrar))",
            "",
            "",
            "",
            [(0, "abrir", None), (5, "cerrar", None)],
        ),
        # Un evento puede hacer imposible la red: a 8, rebosa cierra.
        ("((abrir) (:inline (>= (nivel) 10) ()) (cerrar))", "", "", "", None),
        (
            "((abrir) (:inline (>= (nivel) 6) ()) (cerrar))",
            "",
            "",
            "",
            [(0, "abrir", None), (6, "cerrar", None)],
        ),
        # La precondición de un método solo se exige al aplicarlo (en el 0,01).
        (
            "((abrir) (Vigilar) (:inline (>= (nivel) 5) ()) (cerrar))",
            VIGILAR,
            "",
            "",
            [(0, "abrir", None), (5, "cerrar", None)],
        ),
        # No se espera si no va a cambiar nada.
        ("((:inline (>= (nivel) 5) ()) (abrir) (cerrar))", "", "", "", None),
        # Efectos continuos de una durativa con un proceso: 40 en el 10, 30 en el 20.
        (
            "((calentar) (:inline (<= (temp) 30) ()) (servir))",
            "",
            "",
            "",
            [(0, "calentar", 10), (20, "servir", None)],
        ),
        # :maintain también frente a los eventos: rebosa borra abierto, protegido.
        ("((abrir) (:inline () (:maintain (abierto))) (calentar) (servir))", "", "", "", None),
        (
            "((abrir) (calentar) (servir))",
            "",
            "",
            "",
            [(0, "abrir", None), (0.01, "calentar", 10), (10.02, "servir", None)],
        ),
        # El plan acaba con la red: no se espera después al objetivo de estado.
        ("((abrir))", "", "", "(:goal (>= (nivel) 5))", None),
        (
            "((abrir) (:inline (>= (nivel) 5) ()))",
            "",
            "",
            "(:goal (>= (nivel) 5))",
            [(0, "abrir", None)],
        ),
        # Los eventos en cascada tras una inline con efectos, que deja pasar ε.
        (
            "((:inline () (abierto)) (servir))",
            "",
            "(= (nivel) 9)",
            "(:goal (lleno))",
            [(0.01, "servir", None)],
        ),
    ],
)
def test_solving_with_processes(
    red: str, tareas: str, init: str, goal: str, plan: list[tuple[float, str, float | None]] | None
) -> None:
    assert pasos(resuelve(red, tareas, init, goal)) == plan


def test_durative_actions_overlap() -> None:
    # En [ ], lo de dentro puede ir mientras dura calentar; también esperar a que acabe.
    for red in (
        "([ (calentar) (abrir) ] (:inline (>= (nivel) 5) ()) (cerrar))",
        "([ (calentar) ((abrir) (:inline (>= (nivel) 5) ()) (cerrar)) ])",
    ):
        found = pasos(resuelve(red))
        assert found is not None
        assert [name for _, name, _ in found] == ["calentar", "abrir", "cerrar"]


def test_the_decomposition(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    domain = tmp_path / "dominio.hpdl"
    problem = tmp_path / "problema.hpdl"
    domain.write_text(BANERA.replace("TAREAS", TAREAS), encoding="utf-8")
    problem.write_text(PROBLEMA, encoding="utf-8")
    assert main(["solve", "-q", "-c", "gbfs-tff-pref-tb", str(domain), str(problem)]) == 0
    out = capsys.readouterr().out
    assert "0.000000: (abrir)" in out and "5.000000: (cerrar)" in out
    assert "Rellenar -> m" in out


# --- El tiempo de HPDL en el reloj ------------------------------------------------------------

PREPARAR = """(:task Preparar :parameters ()
    (:method m :precondition () :tasks ((calentar) (:inline (<= (temp) 30) ()) (servir))))"""
RAPIDA = "(:task Rapida :parameters () (:method m :precondition () :tasks ((abrir))))"
# Un instante guardado en una inline: el del método de su tarea compuesta.
PREPARAR2 = """(:task Preparar2 :parameters () (:method m :precondition ()
    :tasks ((:inline () (assign (inicio) ?start)) (calentar)
            ((>= ?start (+ (inicio) 15)) (servir)))))"""
MARCA = """(:task Marca :parameters ()
    (:method m :precondition () :tasks ((abrir) (:inline () (assign (inicio) ?start)))))"""


@pytest.mark.parametrize(
    ("red", "tareas", "init", "plan"),
    [
        # Una tarea inmediata va justo tras la anterior.
        ("((calentar) (! (servir)))", "", "", [(0, "calentar", 10), (10.01, "servir", None)]),
        # Una cota inferior es una espera; una superior, un plazo.
        (
            "((calentar) ((>= ?start 25) (servir)))",
            "",
            "",
            [(0, "calentar", 10), (25, "servir", None)],
        ),
        ("(((<= ?end 8) (calentar)))", "", "", None),
        # Una instantánea acaba cuando empieza; una durativa, su duración después.
        ("(((>= ?end 13) (abrir)))", "", "", [(13, "abrir", None)]),
        ("(((>= ?end 13) (calentar)))", "", "", [(3, "calentar", 10)]),
        ("(((>= ?duration 12) (calentar)))", "", "", None),
        ("(((= ?start 7.5) (servir)))", "", "", [(7.5, "servir", None)]),
        # Una tarea compuesta es un intervalo: empieza con su método y acaba con lo último.
        (
            "(((<= ?end 25) (Preparar)))",
            PREPARAR,
            "",
            [(0.0, "calentar", 10), (20, "servir", None)],
        ),
        ("(((<= ?end 18) (Preparar)))", PREPARAR, "", None),
        (
            "(((>= ?start 5) (Preparar)))",
            PREPARAR,
            "",
            [(5, "calentar", 10), (25, "servir", None)],
        ),
        # Y no acaba antes de su cota, aunque no le quede nada dentro.
        (
            "(((>= ?end 12) (Rapida)) (cerrar))",
            RAPIDA,
            "",
            [(12, "abrir", None), (12.01, "cerrar", None)],
        ),
        (
            "(((>= ?duration 4) (Rapida)) (cerrar))",
            RAPIDA,
            "",
            [(0, "abrir", None), (4, "cerrar", None)],
        ),
        # Los literales temporizados y las ventanas, en su instante; lo que los lee, ε después.
        ("((:inline (lleno) ()) (servir))", "", "(at 7 (lleno))", [(7.01, "servir", None)]),
        (
            "((:inline (abierto) ()) (cerrar))",
            "",
            "(between 3 and 5 (abierto))",
            [(3.01, "cerrar", None)],
        ),
        # Un instante guardado es el valor del reloj.
        (
            "((Preparar2))",
            PREPARAR2,
            "",
            [(0.01, "calentar", 10), (15, "servir", None)],
        ),
        (
            "(((>= ?start 4) (Preparar2)))",
            PREPARAR2,
            "",
            [(4.01, "calentar", 10), (19, "servir", None)],
        ),
        (
            "((Marca) (calentar) ((>= ?start (+ (inicio) 15)) (servir)))",
            MARCA,
            "",
            [(0, "abrir", None), (0.02, "calentar", 10), (15, "servir", None)],
        ),
    ],
)
def test_hpdl_time_with_processes(
    red: str, tareas: str, init: str, plan: list[tuple[float, str, float | None]] | None
) -> None:
    assert pasos(resuelve(red, tareas, init)) == plan


def test_stored_instants_in_actions() -> None:
    acciones = """
  (:action marcar :parameters () :precondition () :effect (assign (inicio) ?start))
  (:durative-action cocer :parameters () :duration (= ?duration 6) :condition ()
    :effect (at start (assign (inicio) ?end)))
  (:durative-action hornear :parameters () :duration (= ?duration 6) :condition ()
    :effect (at end (assign (inicio) ?start)))
  TAREAS"""
    texto = BANERA.replace("TAREAS", acciones)
    for red, plan in (
        ("((marcar) ((>= ?start (+ (inicio) 5)) (servir)))", [(0, "marcar"), (5, "servir")]),
        # Al empezar, ?end es el inicio más la duración; al acabar, ?start es el fin menos ella.
        ("((cocer) ((>= ?start (+ (inicio) 3)) (servir)))", [(0, "cocer"), (9, "servir")]),
        (
            "((abrir) (hornear) ((>= ?start (+ (inicio) 10)) (servir)))",
            [(0, "abrir"), (0.01, "hornear"), (10.01, "servir")],
        ),
    ):
        found = pasos(resuelve(red, texto=texto))
        assert found is not None
        assert [(time, name) for time, name, _ in found] == plan


def test_end_of_a_compound_task_in_an_inline_is_not_supported_yet() -> None:
    tareas = """(:task Preparar3 :parameters () (:method m :precondition ()
        :tasks ((calentar) (:inline () (assign (inicio) ?end)))))"""
    with pytest.raises(UnsupportedFeatureError, match=r"todavía no se admite \?end en una inline"):
        resuelve("((Preparar3))", tareas)


# --- La búsqueda: esperas y heurística --------------------------------------------------------


def tarea_banera(red: str) -> DiscreteHTNTask:
    domain = banera(tareas="")
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain banera)"
            " (:init (= (nivel) 0) (= (temp) 20) (= (inicio) 0))"
            f" (:tasks-goal :tasks {red}))"
        ),
        domain,
    )
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    assert isinstance(task, DiscreteHTNTask)
    return task


def aplica(task: DiscreteHTNTask, state: State, name: str) -> State:
    """El estado tras el paso ``name``, que tiene que ser aplicable (y el único con ese nombre)."""
    (step,) = (a for a in task.applicable(state) if a.name == name)
    found = task.apply(state, step)
    assert found is not None
    return found


def test_waits_go_to_what_the_network_needs() -> None:
    task = tarea_banera("((abrir) (:inline (>= (nivel) 5) ()) (cerrar))")
    state = task.init
    for name in ("@root@goal", "abrir"):
        state = aplica(task, state, name)
    names = [a.name for a in task.applicable(state)]
    # Con un flujo exacto, solo la espera hasta el siguiente cambio: la de δ no.
    assert "_wait-until" in names and "_wait" not in names
    # Que llega justo a lo que espera la inline (servir, fuera de la red, no la detiene).
    after = aplica(task, state, "_wait-until")
    nivel = next(i for i, t in enumerate(task.variables) if t.function == "nivel")
    assert after.values[nivel] == 5
    # Sin nada en marcha, no se espera.
    quieta = tarea_banera("((servir))")
    assert not [a for a in quieta.applicable(quieta.init) if "wait" in a.name]


BREVE = (
    "(:task Breve :parameters () (:method m :precondition () :tasks ((servir) (:inline () ()))))"
)


def test_the_plan_writes_the_instants_of_its_decomposition() -> None:
    # Para un comprobador externo: el instante de cada inline y de cada método, y el fin de cada
    # tarea compuesta, en comentarios detrás de <== (ver pyplanner.plan.htn). La inline (la 3)
    # se cumple cuando el nivel llega a 5, con la temperatura ya por encima de 37.
    red = "(([ (calentar) (abrir) ] (:inline (and (>= (nivel) 5) (>= (temp) 37)) ()) (cerrar)))"
    plan = resuelve(red)
    assert plan is not None
    assert "<==\n; instants\n; inline 3 root 0 10.010000\n; makespan = 10.01" in plan.to_ipc()
    document = plan.to_dict()
    assert document["version"] == SCHEMA_VERSION
    inline = {"id": 3, "parent": "root", "position": 0, "time": 10.01}
    assert document["decomposition"]["inlines"] == [inline]
    validate_document(document)
    # Una tarea compuesta que alargan sus restricciones acaba en su cota, y lo de detrás espera.
    plan = resuelve("( ((>= ?duration 4) (Breve)) (abrir) )", tareas=BREVE)
    instants = "; method 1 0.000000\n; end 1 4.000000\n; inline 4 1 0 0.010000"
    assert instants in cast(Plan, plan).to_ipc()
    assert pasos(plan) == [(0, "servir", None), (4, "abrir", None)]


def test_an_inline_that_changes_what_nobody_reads_leaves_a_separation() -> None:
    # Nadie lee (inicio), y la instanciación quita el efecto de la inline; pero la inline cambia
    # algo, y lo de detrás va ε después, como pide la semántica de HPDL+ (y su comprobador).
    plan = resuelve("((abrir) (:inline () (assign (inicio) 3)) (servir))")
    assert pasos(plan) == [(0, "abrir", None), (0.02, "servir", None)]
    assert "; inline 2 root 0 0.010000" in cast(Plan, plan).to_ipc()
    # Sin efecto, la inline es un instante.
    plan = resuelve("((abrir) (:inline () ()) (servir))")
    assert pasos(plan) == [(0, "abrir", None), (0.01, "servir", None)]


def test_a_second_pass_out_of_budget_says_so() -> None:
    # Sin límite de tiempo, la segunda pasada (la de la tarea ampliada) tiene un presupuesto de
    # nodos. Si lo agota, no está demostrado que no haya plan con ese δ, y lo dice.
    domain = banera(tareas="")
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain banera)"
            " (:init (= (nivel) 0) (= (temp) 20) (= (inicio) 0)) (:tasks-goal :tasks"
            " (([ (calentar) (abrir) ] (:inline (and (>= (nivel) 5) (>= (temp) 37)) ()) (cerrar))))"
            ")"
        ),
        domain,
    )
    config = [PRESETS["gbfs-tff-pref-tb"]]
    result = solve(domain, problem, config, delta=0.1)
    assert result.status is SearchStatus.FAILED
    assert "ha agotado su presupuesto" in result.search.message
    assert "puede haber plan con este δ" in result.search.message
    # Con un límite de tiempo, la segunda pasada no tiene más límite que ese, y lo encuentra.
    assert solve(domain, problem, config, delta=0.1, time_limit=60).plan is not None


def test_waiting_for_what_a_later_task_needs() -> None:
    # Sin restricciones de tiempo, la espera mira solo lo elegible: tras abrir, cerrar no tiene
    # nada que esperar y la búsqueda cerraba enseguida, con lo que la inline de detrás ya no se
    # cumplía. Al agotar la cola, se repite con la tarea ampliada, que mira toda la red.
    red = "((abrir) (cerrar) (:inline (>= (nivel) 1) ()))"
    assert pasos(resuelve(red)) == [(0, "abrir", None), (1, "cerrar", None)]
    assert pasos(resuelve(red, improve=True)) == [(0, "abrir", None), (1, "cerrar", None)]
    task = tarea_banera(red)
    result = search(task, PRESETS["gbfs-tff-pref-tb"])
    assert result.plan is not None and result.widened
    # El plan es de la tarea ampliada: se reconstruye y se comprueba con ella.
    wide = planned_task(task, result)
    assert isinstance(wide, DiscreteHTNTask) and wide.wide and wide.widened() is None
    assert wide.check(result.plan, wide.delta / 10) is None
    # Con restricciones de tiempo, igual: la primera pasada mira solo lo elegible.
    timed = tarea_banera("((abrir) ((<= ?start 100) (cerrar)))")
    assert not timed.wide and cast(DiscreteHTNTask, timed.widened()).wide


TALLER = """
(define (domain taller)
  (:requirements :typing :fluents :htn-expansion :durative-actions :time
    :negative-preconditions)
  (:types oficio)
  (:predicates (hecho) (sabe ?o - oficio))
  (:functions (madera) (ritmo) (libres))
  (:process producir :parameters () :precondition ()
    :effect (increase (madera) (* #t (ritmo))))
  (:durative-action contratar :parameters (?o - oficio) :duration (= ?duration 1)
    :condition (at start (and (sabe ?o) (>= (libres) 1)))
    :effect (and (at end (decrease (libres) 1)) (at end (increase (ritmo) 0.5))))
  (:action construir :parameters () :precondition (>= (madera) 30)
    :effect (and (decrease (madera) 30) (hecho)))
  (:task Obra :parameters ()
    (! (:method con-madera :precondition (>= (madera) 30) :tasks ((construir)))
       (:method con-gente :precondition (and (sabe ?o) (>= (libres) 1))
         :tasks ((contratar ?o) (Obra)))
       (:method esperar :precondition (> (ritmo) 0)
         :tasks ((:inline (>= (madera) 30) ()) (construir))))))
"""


def test_a_small_economy() -> None:
    domain = load_domain(parse_hpdl(TALLER))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain taller) (:objects leñador - oficio)"
            " (:init (sabe leñador) (= (madera) 0) (= (ritmo) 0) (= (libres) 2))"
            " (:tasks-goal :tasks ((Obra))))"
        ),
        domain,
    )
    found = pasos(solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], time_limit=60).plan)
    assert found is not None
    assert found[0] == (0, "contratar leñador", 1) and found[-1][1] == "construir"
    # Contratar a los dos (el ritmo sube a 1) y construir en el 31 es un plan de la jerarquía;
    # esperar tras el primero, y construir en el 61, también. La relajación de los ritmos no ve
    # que contratar al segundo acorta la espera, así que la búsqueda puede dar el segundo.
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    state, total = task.init, 0.0
    for name in (
        "@root@goal",
        *("obra@con-gente", "contratar@start", "_wait-until", "contratar@end") * 2,
        "obra@esperar",
        "_wait-until",
        "obra@esperar@0",
        "construir",
    ):
        step = next(a for a in task.applicable(state) if a.name == name)
        following, cost = task.transition(state, step)
        assert following is not None
        state, total = following, total + cost
    assert task.is_goal(state) and round(total) == 32


# --- Literales temporizados que mira el mundo -------------------------------------------------

AMANECER = """
(define (domain amanecer)
  (:requirements :typing :fluents :time :negative-preconditions :timed-initial-literals
    :htn-expansion)
  (:predicates (sol) (dia) (hecho))
  (:functions (e))
  MUNDO
  (:action enviar :parameters () :precondition PRE :effect (hecho)))
"""
EVENTO = """(:event amanece :parameters () :precondition (and (sol) (not (dia)))
    :effect (and (dia) (increase (e) 5)))"""
PROCESO = "(:process carga :parameters () :precondition (sol) :effect (increase (e) (* #t 1)))"


def amanecer(mundo: str, pre: str, init: str) -> tuple[Domain, Problem]:
    domain = load_domain(parse_hpdl(AMANECER.replace("MUNDO", mundo).replace("PRE", pre)))
    problem = load_problem(
        parse_hpdl(
            f"(define (problem uno) (:domain amanecer) (:init (= (e) 0) {init}) (:goal (hecho))"
            " (:tasks-goal :tasks ((enviar))))"
        ),
        domain,
    )
    return domain, problem


@pytest.mark.parametrize(
    ("mundo", "pre", "init", "instante"),
    [
        (EVENTO, "(>= (e) 5)", "(at 10 (sol))", 10.01),
        (EVENTO, "(>= (e) 5)", "(between 10 and 1000 (sol))", 10.01),
        (EVENTO, "(dia)", "(at 10 (sol))", 10.01),
        (PROCESO, "(>= (e) 5)", "(at 10 (sol))", 15),
    ],
    ids=["evento-numero", "ventana", "evento-hecho", "proceso"],
)
@pytest.mark.parametrize(
    "config", ["astar-blind", "gbfs-goalcount-rnd", "gbfs-tff-pref-tb", "astar-hmax"]
)
def test_timed_literals_the_world_reads(
    mundo: str, pre: str, init: str, instante: float, config: str
) -> None:
    # Un hecho temporizado que solo miran un evento o un proceso se quitaba por no consultarlo
    # ninguna acción, y el evento quedaba sin instanciar. Y la relajación no veía el número que
    # da un evento: con ella, el estado inicial era un callejón sin salida.
    plan = solve(*amanecer(mundo, pre, init), [PRESETS[config]], time_limit=60).plan
    assert pasos(plan) == [(instante, "enviar", None)]  # los instantes del plan van redondeados


def test_timed_literals_the_world_reads_are_valid_for_val(tmp_path: Path) -> None:
    plan = solve(
        *amanecer(EVENTO, "(>= (e) 5)", "(at 10 (sol))"),
        [PRESETS["gbfs-tff-pref-tb"]],
        time_limit=60,
    ).plan
    assert plan is not None
    if VALIDATE.exists():
        domain = AMANECER.replace("MUNDO", EVENTO).replace("PRE", "(>= (e) 5)")
        (tmp_path / "domain.pddl").write_text(domain.replace(":htn-expansion", ""))
        (tmp_path / "problem.pddl").write_text(
            "(define (problem uno) (:domain amanecer) (:init (= (e) 0) (at 10 (sol)))"
            " (:goal (hecho)))"
        )
        result = validate_primitive(
            plan.to_ipc(), tmp_path / "domain.pddl", tmp_path / "problem.pddl"
        )
        assert result.verdict == "valid", result.message


ECLIPSE = """
(define (domain eclipse)
  (:requirements :typing :fluents :time :negative-preconditions :timed-initial-literals REQ)
  (:predicates (sol) (dia) (eclipsado) (hecho))
  (:functions (e))
  (:event amanece :parameters () :precondition (and (sol) (not (dia)))
    :effect (and (dia) (increase (e) 5)))
  (:event tapa :parameters () :precondition (and (dia) (not (eclipsado)))
    :effect (and (eclipsado) (not (sol))))
  (:action enviar :parameters () :precondition (and (sol) (>= (e) 5)) :effect (hecho)))
"""


@pytest.mark.parametrize("config", ["astar-blind", "gbfs-tff-pref-tb", "astar-hmax"])
def test_a_window_on_a_fact_an_event_deletes(config: str, tmp_path: Path) -> None:
    # La ventana del sol abre a las 10, el evento lo borra en ese instante y, como cuando lo
    # borra una acción, la ventana queda cerrada hasta que se abre la siguiente, a las 30. VAL,
    # con los literales temporizados de las dos ventanas, da el mismo plan por válido.
    domain = load_domain(parse_hpdl(ECLIPSE.replace("REQ", ":htn-expansion")))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain eclipse) (:init (= (e) 0)"
            " (between 10 and 20 (sol)) (between 30 and 40 (sol))) (:goal (hecho))"
            " (:tasks-goal :tasks ((enviar))))"
        ),
        domain,
    )
    plan = solve(domain, problem, [PRESETS[config]], time_limit=60).plan
    assert pasos(plan) == [(30.01, "enviar", None)]
    if VALIDATE.exists():
        assert plan is not None
        (tmp_path / "domain.pddl").write_text(ECLIPSE.replace("REQ", ""))
        (tmp_path / "problem.pddl").write_text(
            "(define (problem uno) (:domain eclipse) (:init (= (e) 0) (at 10 (sol))"
            " (at 20 (not (sol))) (at 30 (sol)) (at 40 (not (sol)))) (:goal (hecho)))"
        )
        result = validate_primitive(
            plan.to_ipc(), tmp_path / "domain.pddl", tmp_path / "problem.pddl"
        )
        assert result.verdict == "valid", result.message


# --- Las jerarquías del catálogo: la plana, lo mismo que el motor de PDDL+; las que guían -------


def flat(collection: str, problem: str) -> tuple[Domain, Problem]:
    """La jerarquía plana de un problema PDDL+ del catálogo, la de su traductor."""
    domain_text, problem_text = translated_problem(collection, problem, flat=True)
    domain = load_domain(parse_hpdl(domain_text))
    return domain, load_problem(parse_hpdl(problem_text), domain)


def hpdl_plus(collection: str, problem: str) -> tuple[Domain, Problem]:
    """Un problema de una colección HPDL+ del catálogo (``car-nodrag`` es ``hpdl+/car-nodrag``)."""
    task = catalog_task(f"hpdl+/{collection}", problem)
    domain = read_domain(task.domain)
    return domain, read_problem(task.problem, domain)


def assert_valid(plan: Plan, collection: str, problem: str) -> None:
    """La parte primitiva del plan vale para VAL en un problema PDDL+ del catálogo."""
    if VALIDATE.exists():
        base = catalog_task(collection, problem)
        result = validate_primitive(plan.to_ipc(), base.domain, base.problem)
        assert result.verdict == "valid", result.message


@pytest.mark.parametrize("collection", ["smtplan/car-nodrag", "smtplan/generator-events"])
def test_flat_hierarchies(collection: str) -> None:
    result = solve(*flat(collection, "p01"), [PRESETS["gbfs-tff-pref-tb"]], time_limit=60)
    assert result.plan is not None, result.search.message
    assert_valid(result.plan, collection, "p01")


def test_nonlinear_rates_fall_back_to_discrete_time() -> None:
    # El motor temporal no admite el repostaje (su caudal crece con el tiempo que lleva): como en
    # lo clásico, la tarea pasa al tiempo discretizado, con una nota.
    domain, problem = flat("smtplan/generator-nonlinear", "p01")
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    assert isinstance(task, DiscreteHTNTask)
    assert any("tiempo discretizado" in note for note in task.notes)
    assert solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], time_limit=60).plan is not None


def test_stored_instants_with_continuous_effects_fall_back_to_discrete_time() -> None:
    # El motor temporal no guarda instantes con efectos continuos; en el reloj, son números.
    texto = """
(define (domain horno)
  (:requirements :typing :fluents :htn-expansion :durative-actions :time)
  (:functions (temp) (inicio))
  (:durative-action calentar :parameters () :duration (= ?duration 10)
    :condition () :effect (increase (temp) (* #t 3)))
  (:action servir :parameters () :precondition () :effect ())
  (:task P :parameters () (:method m :precondition ()
    :tasks ((:inline () (assign (inicio) ?start)) (calentar) (:inline (>= (temp) 40) ())
            ((>= ?start (+ (inicio) 15)) (servir))))))
"""
    domain = load_domain(parse_hpdl(texto))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain horno) (:init (= (temp) 20) (= (inicio) 0))"
            " (:tasks-goal :tasks ((P))))"
        ),
        domain,
    )
    task = HTNTask.from_grounding(ground_htn(domain, problem))
    assert isinstance(task, DiscreteHTNTask)
    assert any("tiempo discretizado" in note for note in task.notes)
    plan = solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], time_limit=60).plan
    assert pasos(plan) == [(0.01, "calentar", 10), (15, "servir", None)]


#: Las colecciones HPDL+ del catálogo: jerarquías que guían, cada una sobre una colección PDDL+.
HPDL_PLUS = [
    "car-nodrag",
    "convoys",
    "drones",
    "generator-events",
    "generator-linear",
    "generator-nonlinear",
    "generator-toricelli",
    "greenhouse",
    "planetary",
    "powered-descent",
    "series-drones",
    "series-generator-events",
    "series-generator-linear",
    "series-generator-nonlinear",
    "series-generator-toricelli",
    "settlers",
    "solar-rover",
    "solar-rover-nonlinear",
]
#: Las que no tienen planes de referencia: ningún planificador jerárquico con la semántica de
#: PDDL+ ha resuelto aún ninguno de sus problemas en 60 s (lo dice su ficha).
WITHOUT_PLANS = {"powered-descent"}
#: Las que VAL no puede validar: no admite la ecuación diferencial de la carga (lo dice su ficha).
WITHOUT_VAL = {"solar-rover-nonlinear"}


def test_the_catalog_has_the_hpdl_plus_collections() -> None:
    # Si el catálogo añade una, que se resuelva también aquí.
    assert sorted(c.name for c in catalog() if c.origin == "hpdl+") == HPDL_PLUS


@pytest.mark.parametrize("collection", sorted(set(HPDL_PLUS) - WITHOUT_PLANS))
def test_hpdl_plus_collections(collection: str) -> None:
    # El primer problema de cada una, con un plan cuya parte primitiva vale para VAL en la
    # colección sobre la que va (``[origin] base`` en su ficha): ``pddldomains validate --task``.
    # Y el comprobador de HPDL+ del catálogo no encuentra nada mal en su estructura, su orden ni
    # su tiempo, con los instantes que escribe el plan (S0, S1 y S3).
    result = solve(*hpdl_plus(collection, "p01"), [PRESETS["gbfs-tff-pref-tb"]], time_limit=60)
    assert result.plan is not None, result.search.message
    if collection not in WITHOUT_VAL:
        assert_valid(result.plan, base_of(f"hpdl+/{collection}"), "p01")
    task = catalog_task(f"hpdl+/{collection}", "p01")
    texts = (task.domain.read_text(encoding="utf-8"), task.problem.read_text(encoding="utf-8"))
    found = check_hierarchy(*texts, result.plan.to_ipc())
    assert found.verdict != "invalid", found.problems


def drones_p05(deadline: float | None = None) -> tuple[str, str]:
    """``hpdl+/drones`` p05, con un plazo para cada visita si se da (su plan sin él dura
    201,83)."""
    task = catalog_task("hpdl+/drones", "p05")
    domain = task.domain.read_text(encoding="utf-8")
    problem = task.problem.read_text(encoding="utf-8")
    if deadline is not None:
        visits = [f"(Visitar punto{i})" for i in range(1, 6)]
        before = f"(:tasks-goal :tasks ([ {' '.join(visits)} ]"
        after = " ".join(f"((<= ?end {deadline}) {visit})" for visit in visits)
        assert before in problem
        problem = problem.replace(before, f"(:tasks-goal :tasks ([ {after} ]")
    return domain, problem


def solve_texts(texts: tuple[str, str], **options: Any) -> PlanningResult:
    domain = load_domain(parse_hpdl(texts[0]))
    problem = load_problem(parse_hpdl(texts[1]), domain)
    return solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], time_limit=60, **options)


def test_a_deadline_the_plan_already_meets_does_not_multiply_the_states() -> None:
    # La primera pasada mira solo lo elegible, también con restricciones de tiempo; antes miraba
    # toda la red y esperaba δ, y con un plazo del 10 % no salía en 15 s (en 36, con 106 191
    # nodos). Si agota la cola, la segunda pasada lo hace.
    free = solve_texts(drones_p05())
    assert free.plan is not None and free.plan.makespan == pytest.approx(201.83)
    texts = drones_p05(222.02)
    timed = solve_texts(texts)
    assert timed.plan is not None, timed.search.message
    assert timed.search.statistics.expanded <= 3 * free.search.statistics.expanded
    assert_valid(timed.plan, base_of("hpdl+/drones"), "p05")
    found = check_hierarchy(*texts, timed.plan.to_ipc())
    assert found.verdict != "invalid", found.problems


def test_the_ablation_of_the_waits() -> None:
    # _wait-until mira las condiciones de todas las acciones, no solo de lo que alcanza la red.
    texts = drones_p05(222.02)
    normal, ablated = solve_texts(texts), solve_texts(texts, ablation=["waits"])
    assert normal.ablation == () and ablated.ablation == ("waits",)
    assert ablated.plan is not None
    expanded = normal.search.statistics.expanded, ablated.search.statistics.expanded
    assert expanded[0] != expanded[1]


def test_the_ablation_of_the_second_pass() -> None:
    task = tarea_banera("((abrir) (cerrar) (:inline (>= (nivel) 1) ()))")
    assert search(task, PRESETS["gbfs-tff-pref-tb"]).plan is not None
    ablated = replace(task, ablation=frozenset({"second-pass"}))
    assert ablated.widened() is None
    assert search(ablated, PRESETS["gbfs-tff-pref-tb"]).status is SearchStatus.FAILED


def test_the_ablation_of_the_projection() -> None:
    # La heurística ya no suma lo que falta de las invariantes de generate.
    domain, problem = flat("smtplan/generator-events", "p01")
    config = [PRESETS["gbfs-tff-pref-tb"]]
    normal = solve(domain, problem, config, time_limit=60)
    ablated = solve(domain, problem, config, time_limit=60, ablation=["projection"])
    assert normal.plan is not None and ablated.plan is not None
    assert ablated.ablation == ("projection",)
    expanded = normal.search.statistics.expanded, ablated.search.statistics.expanded
    assert expanded[0] != expanded[1]


def test_an_ablation_that_does_not_apply_says_so() -> None:
    # Sin procesos ni eventos no hay esperas que apagar.
    domain = load_domain(
        parse_hpdl(
            "(define (domain d) (:requirements :htn-expansion) (:predicates (p))"
            " (:action a :parameters () :precondition () :effect (p)))"
        )
    )
    problem = load_problem(
        parse_hpdl("(define (problem q) (:domain d) (:init) (:tasks-goal :tasks ((a))))"), domain
    )
    result = solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], ablation=["waits"])
    assert result.ablation == ()
    assert any("la ablación waits no se aplica" in note for note in result.task.notes)
    with pytest.raises(ValueError, match="ablación desconocida"):
        solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], ablation=["todo"])


def test_a_start_at_zero_is_not_negative() -> None:
    # En generator-linear (motor temporal), el primer repostaje empezaba en −0, que se escribía
    # «-0.000» y el validador del catálogo no lo leía.
    result = solve(
        *hpdl_plus("generator-linear", "p02"), [PRESETS["gbfs-tff-pref-tb"]], time_limit=60
    )
    assert result.plan is not None, result.search.message
    assert "-0.0" not in result.plan.to_ipc()
    assert_valid(result.plan, "smtplan/generator-linear", "p02")


def test_continuous_effects_leave_a_separation() -> None:
    # generator-linear no tiene procesos y va al motor temporal. Con efectos continuos (HPDL+),
    # los repostajes, que dependen uno de otro, van separados por ε, como pide VAL; con la
    # separación 0 de HPDL, el segundo empezaba justo al acabar el primero y VAL no lo admitía.
    result = solve(
        *hpdl_plus("generator-linear", "p03"), [PRESETS["gbfs-tff-pref-tb"]], time_limit=60
    )
    assert result.plan is not None, result.search.message
    assert cast(TemporalHTNTask, result.task).epsilon == pytest.approx(0.01)
    refuels = [s for s in result.plan.steps if s.name == "refuel"]
    assert all(
        cast(float, b.time) >= cast(float, a.time) + cast(float, a.duration) + 0.01 - 1e-9
        for a, b in zip(refuels, refuels[1:], strict=False)
    )
    assert_valid(result.plan, "smtplan/generator-linear", "p03")


def test_improving_the_plan_shortens_it() -> None:
    # En car (acelerar, esperar a la mitad del camino, frenar y parar cuando la velocidad llega a
    # 0), el primer plan acelera lo justo; mejorándolo, la búsqueda encuentra planes más cortos
    # (las esperas cuestan lo que avanzan).
    domain, problem = hpdl_plus("car-nodrag", "p03")
    config = [PRESETS["gbfs-tff-pref-tb"]]
    first = solve(domain, problem, config, time_limit=60).plan
    better = solve(domain, problem, config, time_limit=5, improve=True).plan
    assert first is not None and better is not None
    assert first.makespan is not None and better.makespan is not None
    assert better.makespan < first.makespan - 1


def test_just_enough_fuel() -> None:
    # En generator-nonlinear (generar y, a la vez, repostar de cada depósito, uno detrás de otro),
    # p03 tiene el combustible justo (900 y tres repostajes de 33,3 para 1000): repostando en
    # serie, el redondeo dejaba −10⁻⁹ al final y rompía la invariante (>= (fuelLevel) 0). Con la
    # tolerancia de las comparaciones, no.
    result = solve(
        *hpdl_plus("generator-nonlinear", "p03"), [PRESETS["gbfs-tff-pref-tb"]], time_limit=60
    )
    assert result.plan is not None, result.search.message
    assert [s.name for s in result.plan.steps] == ["generate", *["refuel"] * 3]
    assert_valid(result.plan, "smtplan/generator-nonlinear", "p03")


def test_the_cost_of_a_plan_counts_the_waits() -> None:
    # Para mejorar el plan, su coste: la espera hasta el siguiente cambio cuesta lo que avanza.
    task = tarea_banera("((abrir) (:inline (>= (nivel) 5) ()) (cerrar))")
    result = search(task, PRESETS["gbfs-tff-pref-tb"])
    assert result.plan is not None
    assert path_cost(task, result.plan) == pytest.approx(5 - task.epsilon + 2 * ACTION_COST)


def test_blocks_overlap_with_processes() -> None:
    # En [ ], lo siguiente puede ir mientras dura una acción durativa.
    task = tarea_banera("([ (calentar) (servir) ])")
    state = task.init
    for name in ("@root@goal", "calentar@start"):
        state = aplica(task, state, name)
    assert "servir" in [a.name for a in task.applicable(state)]


def test_checking_with_a_finer_step() -> None:
    # El plan se vuelve a simular con un paso menor, con los pasos de la red en su sitio.
    task = tarea_banera("((abrir) (:inline (>= (nivel) 5) ()) (cerrar))")
    result = search(task, PRESETS["gbfs-tff-pref-tb"])
    assert result.plan is not None
    assert task.check(result.plan, 0.1) is None
    # Sin la espera, la inline no se cumple.
    plan = [i for i in result.plan if task.action_at(i).name != "_wait-until"]
    assert "no es aplicable" in (task.check(plan, 0.1) or "")


# --- Al azar: un oráculo y un comprobador independiente --------------------------------------

SEEDS = 60


@pytest.mark.parametrize("til_event", [False, True], ids=["", "amanecer"])
def test_random_plans_on_the_clock_are_valid_and_none_is_missed(til_event: bool) -> None:
    # Si el oráculo (las esperas en una rejilla de 1, hasta el 30) encuentra un plan, la búsqueda
    # también. Los planes de los dos cumplen la red según el comprobador, y el de la búsqueda, el
    # mundo con un paso menor. Con el amanecer, el literal temporizado de la luz dispara un evento
    # que sube el nivel.
    found = 0
    for seed in range(SEEDS):
        domain_text, problem_text = random_clock_problem(seed, til_event=til_event)
        domain = load_domain(parse_hpdl(domain_text))
        problem = load_problem(parse_hpdl(problem_text), domain)
        task = HTNTask.from_grounding(ground_htn(domain, problem))
        assert isinstance(task, DiscreteHTNTask)
        oracle = grid_plan(task, 1.0, 30.0)
        result = search(task, PRESETS["gbfs-tff-pref-tb"])
        if oracle is not None:
            grid, indices = oracle
            oracle_plan = Plan.from_indices(grid, indices)
            assert check_times(domain, problem, oracle_plan, written=True) is None, seed
            assert_hierarchy(domain_text, problem_text, oracle_plan, seed)
            assert result.plan is not None, seed
            found += 1
        if result.plan is not None:
            searched = cast(DiscreteHTNTask, planned_task(task, result))
            plan = Plan.from_indices(searched, result.plan)
            # Con los instantes que escribe el plan, no con unos que busque el comprobador.
            assert check_times(domain, problem, plan, written=True) is None, seed
            assert_hierarchy(domain_text, problem_text, plan, seed)
            assert searched.check(result.plan, task.delta / 10) is None, seed
    assert found >= SEEDS // 8


def assert_hierarchy(domain: str, problem: str, plan: Plan, seed: int) -> None:
    """El comprobador de HPDL+ del catálogo (``pddldomains validate``) no encuentra nada mal en la
    estructura, el orden ni el tiempo del plan, con los instantes que escribe (S0, S1 y S3). El de
    estas pruebas comparte con el planificador el lector y la idea de qué cambia algo: el del
    catálogo, no. Puede dejar algo sin comprobar: las restricciones con funciones que cambian con
    el mundo. Con VAL (S2, S4 y S5) no se puede: su aplanado no traduce ``?start`` en una inline
    que no es la primera de su método, ni ``?end`` en una durativa."""
    found = check_hierarchy(domain, problem, plan.to_ipc())
    assert found.conditions["S0"] == "valid", (seed, found.problems)
    assert found.verdict != "invalid", (seed, found.problems)


#: Problemas al azar sin restricciones de tiempo (rápidos: unos 75 por segundo).
SEEDS_WITHOUT_CONSTRAINTS = 400


def dos_magnitudes(seed: int) -> tuple[str, str]:
    """La bañera con una red al azar, sin restricciones de tiempo: acciones, bloques ``[ ]`` de
    dos e inlines que esperan al nivel, a la temperatura o a los dos. Las acciones se pueden
    repetir en la red."""
    r = random.Random(seed)
    pool = ["abrir", "cerrar", "servir", "calentar"]

    def inline() -> str:
        k = r.random()
        if k < 0.35:
            return f"(:inline (>= (nivel) {r.randint(1, 7)}) ())"
        if k < 0.55:
            return f"(:inline (>= (temp) {r.randint(22, 38)}) ())"
        nivel = r.randint(1, 6)
        return f"(:inline (and (>= (nivel) {nivel}) (>= (temp) {r.randint(22, 38)})) ())"

    items = []
    for _ in range(r.randint(2, 4)):
        k = r.random()
        if k < 0.35:
            a, b = r.sample(pool, 2)
            items.append(f"[ ({a}) ({b}) ]")
        elif k < 0.65:
            items.append(f"({r.choice(pool)})")
        else:
            items.append(inline())
    problem = (
        "(define (problem uno) (:domain banera)"
        " (:init (= (nivel) 0) (= (temp) 20) (= (inicio) 0))"
        f" (:tasks-goal :tasks ({' '.join(items)})))"
    )
    return BANERA.replace("TAREAS", ""), problem


@pytest.mark.parametrize("generator", ["reloj", "reloj con amanecer", "dos magnitudes"])
def test_random_plans_without_time_constraints_none_is_missed(generator: str) -> None:
    # Sin restricciones, la espera mira solo lo elegible, y se perdían planes (abrir, esperar y
    # cerrar para algo que pide una inline posterior): la segunda pasada, con la tarea ampliada,
    # los recupera. Con el amanecer, la relajación tiene que ver el nivel que da el evento que
    # dispara un literal temporizado: si no, daba por perdidos problemas con solución. El
    # comprobador de la red no admite acciones repetidas en una red: en las de dos magnitudes,
    # solo el mundo con un paso menor. El del catálogo, en todas.
    found = widened = 0
    for seed in range(SEEDS_WITHOUT_CONSTRAINTS):
        if generator != "dos magnitudes":
            domain_text, problem_text = random_clock_problem(
                seed, constraints=False, til_event=generator == "reloj con amanecer"
            )
        else:
            domain_text, problem_text = dos_magnitudes(seed)
        domain = load_domain(parse_hpdl(domain_text))
        problem = load_problem(parse_hpdl(problem_text), domain)
        task = HTNTask.from_grounding(ground_htn(domain, problem))
        assert isinstance(task, DiscreteHTNTask) and not task.timings
        oracle = grid_plan(task, 1.0, 30.0)
        result = search(task, PRESETS["gbfs-tff-pref-tb"])
        if oracle is not None:
            assert result.plan is not None, seed
            found += 1
        if result.plan is not None:
            searched = cast(DiscreteHTNTask, planned_task(task, result))
            widened += result.widened
            plan = Plan.from_indices(searched, result.plan)
            if generator != "dos magnitudes":
                assert check_times(domain, problem, plan, written=True) is None, seed
            assert_hierarchy(domain_text, problem_text, plan, seed)
            assert searched.check(result.plan, task.delta / 10) is None, seed
    assert found >= SEEDS_WITHOUT_CONSTRAINTS // 8 and widened > 0
