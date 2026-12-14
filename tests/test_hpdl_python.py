"""El código Python de HPDL: ``:PyInit`` y las funciones con código."""

import pickle
from pathlib import Path

import pytest

from pyplanner.cli import main
from pyplanner.errors import SchemaValidationError, SemanticError, UnsupportedFeatureError
from pyplanner.grounding.htn import ground_htn
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.hpdl.python import PythonCode, PythonCodeError, PythonNotAllowedError
from pyplanner.loader import load_domain, load_problem
from pyplanner.pddl import parse_pddl
from pyplanner.plan import Plan
from pyplanner.planner import solve
from pyplanner.schema import validate_document
from pyplanner.search.config import PRESETS, SearchConfig
from pyplanner.search.engine import search

CODIGO = """
(define (domain codigo)
  (:requirements :typing :htn-expansion :fluents :durative-actions)
  (:PyInit {
K = 7
def triple(n):
    return 3 * n
})
  (:types obj)
  (:constants Alfa b - obj)
  (:predicates (hecho))
  (:functions
    (doble ?n) { return ?n * 2 }
    (esstr ?x) { return isinstance(?x, str) }
    (esfloat ?n) { return isinstance(?n, float) }
    (largo ?x) { return len(?x) }
    (literal ?x) { return len("?x") }  ; dentro de una cadena, ?x se queda como está
    (konst) { return K }
    (nueve) { return triple(3) }
    (desde ?from ?a-b) {
# ?from en un comentario tampoco cambia
return ?from - ?a-b
}
    (nombre ?x) { return ?x }
    (falla ?n) { return 1 / ?n }
    (valor ?x - obj))
  (:action probar :parameters (?x - obj) :precondition () :effect (hecho))
  (:action asignar :parameters () :precondition () :effect (assign (doble 1) 5))
  (:durative-action esperar :parameters () :duration (= ?duration (doble 2))
    :condition () :effect (at end (hecho)))
  (:task Comprobar :parameters (?x - obj)
    (:method m :precondition CONDICION :tasks ((probar ?x)))))
"""


def tarea(condition: str, tasks: str = "((Comprobar b))", python: bool = True) -> HTNTask:
    domain = load_domain(parse_hpdl(CODIGO.replace("CONDICION", condition)))
    problem = load_problem(
        parse_hpdl(f"(define (problem uno) (:domain codigo) (:init) (:tasks-goal :tasks {tasks}))"),
        domain,
    )
    return HTNTask.from_grounding(ground_htn(domain, problem, python))


def resuelve(task: HTNTask) -> list[str]:
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    if result.plan is None:
        return []
    return [" ".join((s.name, *s.args)) for s in Plan.from_indices(task, result.plan).steps]


@pytest.mark.parametrize(
    ("condition", "solved"),
    [
        ("(= (doble 21) 42)", True),
        ("(= (doble 21) 41)", False),
        ("(= (esstr b) 1)", True),  # los objetos llegan como cadenas
        ("(= (esfloat 3) 1)", True),  # y los números, como float
        ("(= (largo ?x) 1)", True),  # con su nombre declarado: b
        ("(= (largo Alfa) 4)", True),  # Alfa, no alfa
        ("(= (literal ?x) 2)", True),
        ("(= (konst) 7)", True),  # :PyInit
        ("(= (nueve) 9)", True),  # lo que define :PyInit, también
        ("(= (desde 5 2) 3)", True),  # ?from y ?a-b
        ("(> (doble (valor b)) 0)", None),  # un argumento es un nombre o un número
    ],
)
def test_functions_with_code(condition: str, solved: bool | None) -> None:
    if solved is None:
        with pytest.raises(Exception, match="objeto|variable|número"):
            tarea(condition)
        return
    assert bool(resuelve(tarea(condition))) is solved


def test_a_function_that_does_not_give_a_number() -> None:
    with pytest.raises(PythonCodeError, match=r"\(nombre b\) devuelve str"):
        tarea("(= (nombre b) 0)")
    with pytest.raises(PythonCodeError, match=r"\(falla 0.0\) falla: ZeroDivisionError"):
        tarea("(= (falla 0) 0)")


def test_assigning_a_function_with_code() -> None:
    # Como en SIADEX: desde que se asigna, vale lo asignado; antes, lo que da el código.
    assert resuelve(tarea("(= (doble 1) 2)", "((Comprobar b))")) == ["probar b"]
    domain_text = CODIGO.replace("CONDICION", "(= (doble 1) 5)")
    domain = load_domain(parse_hpdl(domain_text))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain codigo) (:init)"
            " (:tasks-goal :tasks ((asignar) (Comprobar b))))"
        ),
        domain,
    )
    task = HTNTask.from_grounding(ground_htn(domain, problem, True))
    assert resuelve(task) == ["asignar", "probar b"]


def test_durations_with_code() -> None:
    task = tarea("()", "((esperar))")
    result = search(task, SearchConfig("gbfs-hadd", "gbfs", "hadd"))
    assert result.plan is not None
    (step,) = Plan.from_indices(task, result.plan).steps
    assert step.duration == 4


def test_the_code_only_runs_if_asked() -> None:
    with pytest.raises(PythonNotAllowedError, match="--python"):
        tarea("(= (doble 21) 42)", python=False)


def test_reading_never_runs_the_code() -> None:
    text = CODIGO.replace("K = 7", "raise SystemExit('no')").replace("CONDICION", "()")
    load_domain(parse_hpdl(text))  # leer y comprobar no ejecuta nada
    domain = load_domain(parse_hpdl(text))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain codigo) (:init) (:tasks-goal :tasks ((Comprobar b))))"
        ),
        domain,
    )
    with pytest.raises(PythonCodeError, match=":PyInit"):
        resuelve(HTNTask.from_grounding(ground_htn(domain, problem, True)))


def test_compiled_code_is_not_copied() -> None:
    # Al pasar a otro proceso, se vuelve a compilar.
    code = PythonCode({"doble": (("?n",), "return ?n * 2")}, ("K = 1",))
    assert code[("doble", ("4",))] == 8
    copy = pickle.loads(pickle.dumps(code))
    assert copy._namespace is None and copy[("doble", ("5",))] == 10


def test_numbers_as_arguments() -> None:
    # Solo en HPDL, y solo para las funciones con código.
    document = parse_hpdl(CODIGO.replace("CONDICION", "(= (doble 21) 42)"))
    validate_document(document)
    pddl = parse_pddl(
        "(define (domain d) (:requirements :fluents) (:functions (f ?x)) (:action a :parameters ()"
        " :precondition (> (f ?y) 0) :effect ()))".replace("?y", "?x").replace("()", "(?x)", 1)
    )
    pddl["actions"][0]["precondition"]["left"]["args"] = [3.0]
    with pytest.raises(SchemaValidationError, match="número como argumento"):
        validate_document(pddl)
    with pytest.raises(SemanticError, match="solo puede ser argumento de una función con código"):
        tarea("(= (valor 3) 0)")


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    domain = tmp_path / "dominio.hpdl"
    problem = tmp_path / "problema.hpdl"
    domain.write_text(CODIGO.replace("CONDICION", "(= (doble 21) 42)"), encoding="utf-8")
    problem.write_text(
        "(define (problem uno) (:domain codigo) (:init) (:tasks-goal :tasks ((Comprobar b))))",
        encoding="utf-8",
    )
    common = ["solve", "-q", "-c", "gbfs-tff-pref-tb", str(domain), str(problem)]
    assert main(common) != 0
    assert "--python" in capsys.readouterr().err
    assert main([*common, "--python"]) == 0
    assert "(probar b)" in capsys.readouterr().out


def test_portfolio_with_code() -> None:
    domain = load_domain(parse_hpdl(CODIGO.replace("CONDICION", "(= (konst) 7)")))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain codigo) (:init) (:tasks-goal :tasks ((Comprobar b))))"
        ),
        domain,
    )
    configs = [PRESETS["gbfs-tff-pref-tb"], PRESETS["gbfs-goalcount-rnd"]]
    result = solve(domain, problem, configs, time_limit=30, python=True)
    assert result.plan is not None


def test_derived_predicates_with_code_are_not_supported_yet() -> None:
    text = (
        CODIGO.replace("CONDICION", "()")
        .replace("(:predicates (hecho))", "(:predicates (hecho) (listo ?x - obj))")
        .replace("(:action probar", "(:derived (listo ?x - obj) { return 1 })\n  (:action probar")
        .replace(":fluents", ":fluents :derived-predicates")
    )
    with pytest.raises(UnsupportedFeatureError, match="derivado con código"):
        load_domain(parse_hpdl(text))
