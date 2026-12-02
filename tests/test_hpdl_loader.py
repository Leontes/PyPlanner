"""Fase 2 de HPDL: tareas, métodos, redes, variables libres, requisitos y lo que aún falta."""

from typing import Any

import pytest

from pyplanner.errors import SemanticError, UndeclaredRequirementError, UnsupportedFeatureError
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import (
    And,
    Atom,
    Bind,
    Comparison,
    CompoundTask,
    Constant,
    Domain,
    Equals,
    Exists,
    Forall,
    Inline,
    Maintain,
    Method,
    Not,
    Parallel,
    Parameter,
    Permutation,
    Print,
    Release,
    Sequence,
    SortBy,
    SortKey,
    TaskCall,
    TypeTest,
    Variable,
    VariableValue,
)

REQUIREMENTS = (
    ":typing :negative-preconditions :disjunctive-preconditions :equality :fluents "
    ":htn-expansion :universal-preconditions"
)

DOMAIN = f"""
(define (domain Taller)
  (:requirements {REQUIREMENTS})
  (:types pieza máquina - object Torno - máquina)
  (:constants Fresa1 - máquina)
  (:predicates (libre ?m - máquina) (hecha ?p - pieza) (en ?p - pieza ?m - máquina)
               (cargada ?m - máquina) (marca))
  (:functions (coste ?m - máquina) (tiempo-total))
  (:action cargar
    :parameters (?p - pieza ?m - máquina)
    :precondition (and (libre ?m) (!= ?m Fresa1))
    :effect (and (en ?p ?m) (not (libre ?m)) (:maintain (cargada ?m))))
  (:action procesar
    :parameters (?p - pieza)
    :precondition (and (en ?p ?m) (bind ?c (coste ?m)) (< ?c 10))
    :effect (and (hecha ?p) (increase (tiempo-total) 1)))
  (:action descargar
    :parameters (?p - pieza ?m - máquina)
    :precondition (en ?p ?m)
    :effect (and (not (en ?p ?m)) (libre ?m) (not (:maintain (cargada ?m)))))
  (:task Fabricar
    :parameters (?p - pieza)
    (! (:method ya-hecha :precondition (hecha ?p) :tasks ())
       (:method en-torno
         :precondition (:sortby ?c :asc (and (libre ?m - Torno) (bind ?c (coste ?m))))
         :tasks ((cargar ?p ?m) !(procesar ?p) (descargar ?p ?m)))))
  (:task FabricarTodo
    :parameters (?a ?b - pieza)
    (:random
      (:method juntas :tasks [ (Fabricar ?a) (Fabricar ?b) ])
      (:method en-cualquier-orden :tasks < (Fabricar ?a) (Fabricar ?b) >)
      (:method con-marca
        :tasks ((:inline (forall (?x - pieza) (not (hecha ?x))) (marca))
                (:!inline (marca) ())
                (:inline (:print "elige" ?q) ())
                (Fabricar ?q)))))
)
"""

PROBLEM = """
(define (problem Lunes) (:domain Taller)
  (:requirements :typing)
  (:objects P1 P2 - pieza T1 - Torno M2 - máquina Peña PEÑA - pieza)
  (:init (libre T1) (libre M2) (= (coste T1) 3) (= (coste M2) 1) (= (coste Fresa1) 5)
         (= (tiempo-total) 0))
  (:tasks-goal :tasks ((FabricarTodo P1 ?otra)))
  (:goal (hecha P1)))
"""


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain(parse_hpdl(DOMAIN, "taller.hpdl"))


def task(domain: Domain, name: str) -> CompoundTask:
    return next(t for t in domain.tasks if t.name == name)


def method(domain: Domain, task_name: str, name: str) -> Method:
    return next(m for m in task(domain, task_name).methods if m.name == name)


def action(domain: Domain, name: str) -> Any:
    return next(a for a in domain.actions if a.name == name)


v = Variable


def test_domain_is_hpdl_with_its_spelling(domain: Domain) -> None:
    assert domain.language == "hpdl"
    assert [t.name for t in domain.tasks] == ["fabricar", "fabricartodo"]
    spelling = dict(domain.spelling)
    assert spelling["taller"] == "Taller" and spelling["fabricartodo"] == "FabricarTodo"
    assert ":htn-expansion" in domain.requirements


def test_hpdl_formulas_and_effects(domain: Domain) -> None:
    cargar = action(domain, "cargar")
    assert cargar.precondition == And(
        (Atom("libre", (v("?m"),)), Not(Equals(v("?m"), Constant("fresa1"))))
    )
    effect = cargar.effect
    assert isinstance(effect, And)
    assert Maintain(Atom("cargada", (v("?m"),))) in effect.args
    released = action(domain, "descargar").effect
    assert isinstance(released, And)
    assert Release(Atom("cargada", (v("?m"),))) in released.args


def test_action_precondition_variables_go_to_exists(domain: Domain) -> None:
    precondition = action(domain, "procesar").precondition
    assert isinstance(precondition, Exists)
    assert precondition.parameters == (Parameter("?m", ("máquina",)),)
    conjunction = precondition.arg
    assert isinstance(conjunction, And)
    atom, bind, compare = conjunction.args
    assert atom == Atom("en", (v("?p"), v("?m")))
    assert isinstance(bind, Bind) and bind.variable == v("?c")
    assert isinstance(compare, Comparison)
    assert compare == Comparison("<", VariableValue(v("?c")), compare.right)


def test_task_with_cut_and_method_variables(domain: Domain) -> None:
    fabricar = task(domain, "fabricar")
    assert fabricar.cut and not fabricar.random
    assert fabricar.parameters == (Parameter("?p", ("pieza",)),)
    assert method(domain, "fabricar", "ya-hecha").network == Sequence()
    en_torno = method(domain, "fabricar", "en-torno")
    # ?m tiene el tipo escrito (Torno, más estrecho que el del predicado); ?c es numérica.
    assert en_torno.variables == (Parameter("?m", ("torno",)),)
    assert en_torno.numeric_variables == ("?c",)
    precondition = en_torno.precondition
    assert isinstance(precondition, SortBy)
    assert precondition.keys == (SortKey(v("?c")),)
    conjunction = precondition.arg
    assert isinstance(conjunction, And)
    literal, bind = conjunction.args
    assert literal == And((Atom("libre", (v("?m"),)), TypeTest(v("?m"), ("torno",))))
    assert isinstance(bind, Bind)
    assert en_torno.network == Sequence(
        (
            TaskCall("cargar", (v("?p"), v("?m")), primitive=True),
            TaskCall("procesar", (v("?p"),), primitive=True, immediate=True),
            TaskCall("descargar", (v("?p"), v("?m")), primitive=True),
        )
    )


def test_random_methods_and_blocks(domain: Domain) -> None:
    assert task(domain, "fabricartodo").random
    calls = (TaskCall("fabricar", (v("?a"),)), TaskCall("fabricar", (v("?b"),)))
    assert method(domain, "fabricartodo", "juntas").network == Parallel(calls)
    assert method(domain, "fabricartodo", "en-cualquier-orden").network == Permutation(calls)


def test_inlines_and_inferred_variables(domain: Domain) -> None:
    con_marca = method(domain, "fabricartodo", "con-marca")
    # ?q no tiene tipo escrito: se infiere de (Fabricar ?q).
    assert con_marca.variables == (Parameter("?q", ("pieza",)),)
    network = con_marca.network
    assert isinstance(network, Sequence)
    first, cut, show, call = network.children
    assert isinstance(first, Inline) and isinstance(first.condition, Forall)
    assert first.effect == Atom("marca")
    assert isinstance(cut, Inline) and cut.cut and cut.effect == And()
    assert isinstance(show, Inline) and show.condition == Print(("elige", "?q"))
    assert call == TaskCall("fabricar", (v("?q"),))


def test_problem_with_goal_network_and_state_goal(domain: Domain) -> None:
    problem = load_problem(parse_hpdl(PROBLEM, "lunes.hpdl"), domain)
    assert problem.language == "hpdl"
    assert problem.goal_variables == (Parameter("?otra", ("pieza",)),)
    assert problem.tasks_goal == Sequence((TaskCall("fabricartodo", (Constant("p1"), v("?otra"))),))
    assert problem.goal == Atom("hecha", (Constant("p1"),))
    # Solo las letras ASCII se pliegan: Peña y PEÑA son objetos distintos, como en SIADEX.
    names = {o.name for o in problem.objects}
    assert {"peña", "peÑa"} <= names
    assert dict(problem.spelling)["peÑa"] == "PEÑA"


def test_state_goal_is_optional(domain: Domain) -> None:
    text = PROBLEM.replace("(:goal (hecha P1))", "")
    assert load_problem(parse_hpdl(text), domain).goal == And()


def replace(old: str, new: str) -> str:
    assert old in DOMAIN
    return DOMAIN.replace(old, new)


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        (
            replace("(Fabricar ?q)))))", "(Hornear ?q)))))"),
            SemanticError,
            "tarea o acción 'hornear' no declarada",
        ),
        (replace("(Fabricar ?q)))))", "(Fabricar)))))"), SemanticError, "espera 1 argumentos"),
        (replace("(:method juntas", "(:method con-marca"), SemanticError, "dos métodos"),
        (replace("(:task FabricarTodo", "(:task cargar"), SemanticError, "ya se ha definido"),
        (
            replace("(bind ?c (coste ?m)) (< ?c 10)", "(bind ?c (coste ?m)) (hecha ?c)"),
            SemanticError,
            "como número y como objeto",
        ),
        (
            replace('(:inline (:print "elige" ?q) ())', "(:inline (libre ?q) ())"),
            SemanticError,
            "que no tienen relación",
        ),
        (
            replace("(:maintain (cargada ?m))", "(cargada ?m - Torno)"),
            SemanticError,
            "solo puede ir en una condición",
        ),
        (
            replace("(hecha ?p) (increase", "(hecha ?p) (cargada ?m) (increase"),
            UnsupportedFeatureError,
            "que liga la precondición",
        ),
        (replace(":htn-expansion", ""), UndeclaredRequirementError, ":htn-expansion"),
        (
            replace(
                "(:method ya-hecha :precondition (hecha ?p)",
                "(:method ya-hecha :precondition (or (hecha ?p) (marca))",
            ).replace(":disjunctive-preconditions", ""),
            UndeclaredRequirementError,
            ":disjunctive",
        ),
        (replace(":fluents", ""), UndeclaredRequirementError, ":fluents"),
        (
            replace("(:task Fabricar\n", '(:task Fabricar :meta ((:tag n "t"))\n'),
            UndeclaredRequirementError,
            ":metatags",
        ),
    ],
)
def test_domain_errors(text: str, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        load_domain(parse_hpdl(text))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda t: t.replace("(:types", "(:customization (= :time-unit :hours)) (:types"),
            ":customization",
        ),
        (lambda t: t.replace("(:types", "(:PyInit { x = 1 }) (:types"), "PyInit"),
        (
            lambda t: t.replace("(tiempo-total))", "(tiempo-total) (doble ?n) { return ?n })"),
            "código",
        ),
        (
            lambda t: t.replace("Torno - máquina", "Torno - (either máquina pieza)"),
            "herencia múltiple",
        ),
        (
            lambda t: t.replace(":tasks [ (Fabricar ?a)", ":tasks [ (>= ?start 5) (Fabricar ?a)"),
            "restricción de tiempo",
        ),
        (lambda t: t.replace("(:!inline (marca) ())", "(:achieve (marca))"), ":achieve"),
        (
            lambda t: t.replace(
                "(:task Fabricar\n",
                "(:durative-action tardar :parameters () :duration (= ?duration 1) "
                ":condition () :effect (at end (marca)))\n  (:task Fabricar\n",
            ),
            "acción durativa",
        ),
    ],
)
def test_not_yet_supported(change: Any, message: str) -> None:
    text = change(DOMAIN).replace(":fluents", ":fluents :durative-actions")
    with pytest.raises(UnsupportedFeatureError, match=message):
        load_domain(parse_hpdl(text))


def test_problem_errors(domain: Domain) -> None:
    timed = PROBLEM.replace("(libre M2)", "(libre M2) (between 1 and 5 (marca))").replace(
        "(:requirements :typing)", "(:requirements :typing :timed-initial-literals)"
    )
    with pytest.raises(UnsupportedFeatureError, match="literal inicial temporizado"):
        load_problem(parse_hpdl(timed), domain)
    unknown = PROBLEM.replace("(FabricarTodo P1 ?otra)", "(FabricarTodo P1 P9)")
    with pytest.raises(SemanticError, match="'p9' no declarado"):
        load_problem(parse_hpdl(unknown), domain)
    wrong_type = PROBLEM.replace("(FabricarTodo P1 ?otra)", "(FabricarTodo P1 M2)")
    with pytest.raises(SemanticError, match="no es del tipo"):
        load_problem(parse_hpdl(wrong_type), domain)


def test_languages_cannot_be_mixed(domain: Domain) -> None:
    from pyplanner.pddl import parse_pddl

    pddl = parse_pddl("(define (problem p) (:domain taller) (:objects) (:init) (:goal (marca)))")
    with pytest.raises(SemanticError, match="PDDL y el dominio no"):
        load_problem(pddl, domain)
