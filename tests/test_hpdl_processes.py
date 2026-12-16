"""Procesos y eventos de PDDL+ en HPDL: se leen y se comprueban; la búsqueda jerárquica todavía
no los resuelve."""

import re
from pathlib import Path

import pytest

from pyplanner.cli import main
from pyplanner.errors import SemanticError, UndeclaredRequirementError, UnsupportedFeatureError
from pyplanner.grounding.htn import ground_htn
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import ContinuousEffect, Domain
from pyplanner.pddl import parse_pddl
from pyplanner.plan import Plan
from pyplanner.planner import solve
from pyplanner.search.config import PRESETS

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


def resuelve(red: str, tareas: str = "", init: str = "", goal: str = "") -> Plan | None:
    domain = banera(tareas=tareas)
    nivel = "" if "(nivel)" in init else "(= (nivel) 0)"  # 0, salvo que el ejemplo diga otro
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain banera)"
            f" (:init {nivel} (= (temp) 20) (= (inicio) 0) {init})"
            f" (:tasks-goal :tasks {red}) {goal})"
        ),
        domain,
    )
    return solve(domain, problem, [PRESETS["gbfs-tff-pref-tb"]], time_limit=60).plan


def pasos(plan: Plan | None) -> list[tuple[float, str, float | None]] | None:
    if plan is None:
        return None
    return [(s.time, " ".join((s.name, *s.args)), s.duration) for s in plan.steps]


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
    assert "0.000: (abrir)" in out and "5.000: (cerrar)" in out
    assert "Rellenar -> m" in out


@pytest.mark.parametrize(
    ("red", "tareas", "init", "what"),
    [
        ("((calentar) (! (servir)))", "", "", "tareas inmediatas"),
        ("((calentar) ((>= ?start 25) (servir)))", "", "", "restricciones de tiempo"),
        (
            "((Preparar))",
            "(:task Preparar :parameters () (:method m :precondition ()"
            " :tasks ((:inline () (assign (inicio) ?start)) (servir))))",
            "",
            "instantes guardados",
        ),
        ("((servir))", "", "(at 5 (lleno))", "literales temporizados"),
    ],
)
def test_hpdl_time_with_processes_is_not_supported_yet(
    red: str, tareas: str, init: str, what: str
) -> None:
    text = BANERA.replace(":time", ":time :timed-initial-literals") if init else BANERA
    domain = banera(text, tareas)
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain banera)"
            f" (:init (= (nivel) 0) (= (temp) 20) (= (inicio) 0) {init})"
            f" (:tasks-goal :tasks {red}))"
        ),
        domain,
    )
    with pytest.raises(UnsupportedFeatureError, match=f"todavía no se admiten.*{what}"):
        ground_htn(domain, problem)
