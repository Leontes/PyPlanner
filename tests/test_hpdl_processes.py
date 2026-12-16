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


def test_solving_is_not_supported_yet() -> None:
    domain = banera()
    problem = load_problem(parse_hpdl(PROBLEMA), domain)
    with pytest.raises(UnsupportedFeatureError, match="todavía no se admiten procesos ni eventos"):
        ground_htn(domain, problem)
    # Solo con un evento, también: la búsqueda lo ignoraría.
    text = re.sub(r"\(:process .*?#t 1\)\)\)", "", BANERA, flags=re.S)
    domain = banera(text)
    problem = load_problem(parse_hpdl(PROBLEMA), domain)
    with pytest.raises(UnsupportedFeatureError, match="el evento 'rebosa'"):
        ground_htn(domain, problem)


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    domain = tmp_path / "dominio.hpdl"
    problem = tmp_path / "problema.hpdl"
    domain.write_text(BANERA.replace("TAREAS", TAREAS), encoding="utf-8")
    problem.write_text(PROBLEMA, encoding="utf-8")
    assert main(["check", str(domain), str(problem)]) == 0
    assert "2 procesos, 1 eventos" in capsys.readouterr().out
    assert main(["solve", "-q", "-c", "gbfs-tff-pref-tb", str(domain), str(problem)]) == 2
    assert "todavía no se admiten procesos ni eventos" in capsys.readouterr().err
