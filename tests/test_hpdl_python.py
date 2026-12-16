"""El código Python de HPDL: ``:PyInit``, las funciones y los derivados con código."""

import pickle
from dataclasses import replace
from pathlib import Path

import pytest

from pyplanner.cli import main
from pyplanner.errors import SchemaValidationError, SemanticError, UnsupportedFeatureError
from pyplanner.grounding.grounder import ground
from pyplanner.grounding.htn import ground_htn
from pyplanner.grounding.htn_python import _Patterns, derived_facts
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.hpdl.python import PythonCode, PythonCodeError, PythonNotAllowedError
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import Domain, Problem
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


DERIVADOS = """
(define (domain derivados)
  (:requirements :typing :htn-expansion :derived-predicates)
  (:PyInit { LLAMADAS = [] })
  (:types obj otro)
  (:constants a b c d e - obj f - otro)
  (:predicates (p ?x - obj) (vecino ?x ?y - obj) (positivo ?x - obj) (es-b ?x - obj)
    (par ?x ?y ?z - obj) (hecho))
  (:derived (vecino ?x ?y - obj) {
LLAMADAS.append(("vecino", ?x))
if ?x == "a":
    VECINOS
})
  (:derived (positivo ?x - obj) {
LLAMADAS.append(("positivo", ?x))
return ?x == "a"
})
  (:derived (es-b ?x - obj) { return ?x == "b" })
  (:derived (par ?x ?y ?z - obj) {
?y.extend(["b", "c"])
?z.extend(["d", "e"])
return False  # con variables libres, no cuenta
})
  (:action marcar :parameters (?y - obj) :precondition () :effect (p ?y))
  (:action juntar :parameters (?y ?z - obj) :precondition () :effect (hecho))
  (:action ok :parameters (?x - obj) :precondition (positivo ?x) :effect (hecho))
  (:task Vecinos :parameters ()
    (:method m :precondition CONDICION :tasks ((marcar ?y))))
  (:task Encadenar :parameters ()
    (:method m :precondition ()
      :tasks ((:inline (! (vecino a ?y)) ()) (:inline (es-b ?y) ()) (marcar ?y))))
  (:task Pares :parameters ()
    (:method m :precondition (! (par a ?y ?z)) :tasks ((juntar ?y ?z)))))
"""


def derivados(
    tasks: str,
    condition: str = "()",
    vecinos: str = '?y.extend(["b", "c"])',
    python: bool = True,
) -> tuple[Domain, Problem]:
    text = DERIVADOS.replace("CONDICION", condition).replace("VECINOS", vecinos)
    domain = load_domain(parse_hpdl(text))
    problem = load_problem(
        parse_hpdl(
            f"(define (problem uno) (:domain derivados) (:init (p c)) (:tasks-goal :tasks {tasks}))"
        ),
        domain,
    )
    return domain, problem


def resuelve_derivados(tasks: str, condition: str = "()") -> list[str]:
    domain, problem = derivados(tasks, condition)
    return resuelve(HTNTask.from_grounding(ground_htn(domain, problem, True)))


@pytest.mark.parametrize(
    ("tasks", "condition", "plan"),
    [
        # Las variables libres llegan como listas que el código rellena, y las ligaduras salen
        # en el orden en que las da: un corte se queda con la primera.
        ("((Vecinos))", "(! (vecino a ?y))", ["marcar b"]),
        ("((Vecinos))", "(and (vecino a ?y) (p ?y))", ["marcar c"]),
        ("((Vecinos))", "(vecino b ?y)", []),
        # Con todo ligado, cierto o falso según lo que devuelve (en SIADEX, siempre falso).
        ("((ok a))", "()", ["ok a"]),
        ("((ok b))", "()", []),
        # Lo que liga una inline está ligado en las siguientes.
        ("((Encadenar))", "()", ["marcar b"]),
        # Con varias libres, en el orden de SIADEX: el último valor de cada una va primero.
        ("((Pares))", "()", ["juntar b e"]),
    ],
)
def test_derived_predicates_with_code(tasks: str, condition: str, plan: list[str]) -> None:
    assert resuelve_derivados(tasks, condition) == plan


def test_derived_facts_and_calls() -> None:
    domain, problem = derivados("((Vecinos) (Pares) (ok a))", "(! (vecino a ?y))")
    code = PythonCode.of(domain, problem)
    assert code is not None
    domain, problem = derived_facts(domain, problem, code)
    assert not domain.derived
    facts = [str(atom) for atom in problem.init_order]
    assert facts == [
        "(p c)",
        "(positivo a)",
        "(vecino a b)",
        "(vecino a c)",
        "(es-b b)",  # en Encadenar, aunque no se use
        "(par a b e)",
        "(par a c e)",
        "(par a b d)",
        "(par a c d)",
    ]
    # Se llama con lo que llega ligado: los parámetros de la acción, para cada objeto de su
    # tipo, y la constante a.
    calls = [("positivo", x) for x in "abcde"] + [("vecino", "a")]
    assert code._compiled()["LLAMADAS"] == calls


def test_derived_combinations() -> None:
    derived = {
        "t": (("?x", "?y", "?z"), "?x += [1, 2]\n?y += [3, 4]\n?z += [5, 6]"),
        "u": (("?x", "?y"), "?x.append(1)"),
    }
    code = PythonCode({}, derived=derived)
    assert code.call_derived("t", (None, None, None)) == [
        (1, 4, 6),
        (2, 4, 6),
        (1, 3, 6),
        (2, 3, 6),
        (1, 4, 5),
        (2, 4, 5),
        (1, 3, 5),
        (2, 3, 5),
    ]
    assert code.call_derived("u", (None, None)) == []  # ?y no tiene ningún valor


@pytest.mark.parametrize(
    ("vecinos", "error"),
    [
        ('?y.append("zeta")', r"'zeta', que no es un objeto declarado \(crear objetos"),
        ("?y.append(3)", "3, que no es un objeto declarado"),
        ('?y.append("f")', "'f', que no es de tipo obj"),
        ('raise ValueError("mal")', r"\(vecino a \?\) falla: ValueError: mal"),
    ],
)
def test_derived_code_errors(vecinos: str, error: str) -> None:
    domain, problem = derivados("((Vecinos))", "(vecino a ?y)", vecinos)
    with pytest.raises(PythonCodeError, match=error):
        ground_htn(domain, problem, True)


def test_derived_code_that_does_not_give_a_truth_value() -> None:
    domain, problem = derivados("((ok a))")
    domain = replace(
        domain,
        derived=tuple(
            replace(r, code="return ?x") if r.predicate == "positivo" else r for r in domain.derived
        ),
    )
    with pytest.raises(PythonCodeError, match=r"\(positivo a\) devuelve str"):
        ground_htn(domain, problem, True)


def test_derived_code_only_runs_if_asked() -> None:
    domain, problem = derivados("((Vecinos))", "(vecino a ?y)")
    with pytest.raises(PythonNotAllowedError, match="código en vecino, positivo, es-b…"):
        ground_htn(domain, problem)


def test_derived_with_and_without_code() -> None:
    text = DERIVADOS.replace("CONDICION", "()").replace(
        "  (:action marcar", "  (:derived (vecino ?x ?y - obj) (p ?x))\n  (:action marcar"
    )
    domain = load_domain(parse_hpdl(text))
    problem = load_problem(
        parse_hpdl("(define (problem uno) (:domain derivados) (:tasks-goal :tasks ((Vecinos))))"),
        domain,
    )
    with pytest.raises(UnsupportedFeatureError, match="reglas con código y sin él: vecino"):
        ground_htn(domain, problem, True)


def test_derived_code_is_only_for_the_hierarchical_search() -> None:
    # El instanciador clásico no lo tomaría por siempre cierto: da un error.
    domain, problem = derivados("((Vecinos))", "(vecino a ?y)")
    with pytest.raises(UnsupportedFeatureError, match="'vecino' tiene código Python"):
        ground(domain, problem)


LEE = """
(define (domain lee)
  (:requirements :typing :htn-expansion :fluents :derived-predicates :durative-actions
    :conditional-effects :negative-preconditions)
  (:PyInit { PYINIT })
  (:types obj)
  (:constants Alfa b c - obj)
  (:predicates (p ?x - obj) (hecho) (otro ?x ?y - obj))
  (:functions
    (cuenta) {
import siadex
return len(siadex.get_lunifiers(("p", None)))
}
    (oculta) { return ayuda() }
    (version) {
import siadex
return siadex.ver().startswith("PyPlanner")
}
    (total))
  (:derived (otro ?x ?y - obj) {
import siadex
for (z,) in siadex.get_lunifiers(("p", None)):
    if z != ?x:
        ?y.append(z)
})
  ACCION
  (:action marcar :parameters (?y - obj) :precondition () :effect (p ?y))
  (:task Leer :parameters () (:method m :precondition () :tasks RED)))
"""


def lee(
    accion: str = "",
    red: str = "((x))",
    init: str = "(p Alfa) (p c)",
    pyinit: str = "pass",
) -> list[str]:
    text = LEE.replace("ACCION", accion).replace("RED", red).replace("PYINIT", pyinit)
    domain = load_domain(parse_hpdl(text))
    problem = load_problem(
        parse_hpdl(
            f"(define (problem uno) (:domain lee) (:init {init} (= (total) 0))"
            " (:tasks-goal :tasks ((Leer))))"
        ),
        domain,
    )
    return resuelve(HTNTask.from_grounding(ground_htn(domain, problem, True)))


def accion(precondition: str = "()", effect: str = "(hecho)") -> str:
    return f"(:action x :parameters () :precondition {precondition} :effect {effect})"


@pytest.mark.parametrize(
    ("accion_", "red", "init", "plan"),
    [
        # Lo que lee el estado se evalúa en la búsqueda, en el estado de cada momento (en
        # SIADEX, get_lunifiers devuelve una tupla vacía).
        (accion("(= (cuenta) 2)"), "((x))", "(p Alfa) (p c)", ["x"]),
        (accion("(= (cuenta) 2)"), "((x))", "(p Alfa)", []),
        (accion("(= (cuenta) 2)"), "((marcar b) (x))", "(p Alfa)", ["marcar b", "x"]),
        (accion("(not (> (cuenta) 1))"), "((x))", "(p Alfa) (p c)", []),
        (accion("(not (> (cuenta) 1))"), "((x))", "(p Alfa)", ["x"]),
        (accion("(and (bind ?v (cuenta)) (> ?v 1))"), "((x))", "(p Alfa) (p c)", ["x"]),
        (accion("(= (version) 1)"), "((x))", "", ["x"]),
        # Un derivado que lee el estado: en un método, en una inline y en una acción.
        ("", "((:inline (otro Alfa ?y) ()) (marcar ?y))", "(p Alfa) (p c)", ["marcar c"]),
        ("", "((:inline (otro Alfa ?y) ()) (marcar ?y))", "(p Alfa)", []),
        (accion("(otro c ?y)"), "((x))", "(p Alfa)", ["x"]),
        (accion("(otro c ?y)"), "((x))", "(p c)", []),
    ],
)
def test_code_that_reads_the_state(accion_: str, red: str, init: str, plan: list[str]) -> None:
    assert lee(accion_, red, init) == plan


def test_a_method_with_code_that_reads_the_state() -> None:
    text = LEE.replace("ACCION", "").replace(
        "(:method m :precondition () :tasks RED)",
        "(:method m :precondition (! (otro Alfa ?y)) :tasks ((marcar ?y)))",
    )
    domain = load_domain(parse_hpdl(text.replace("PYINIT", "pass")))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain lee) (:init (p Alfa) (p c) (p b))"
            " (:tasks-goal :tasks ((Leer))))"
        ),
        domain,
    )
    task = HTNTask.from_grounding(ground_htn(domain, problem, True))
    assert resuelve(task) == ["marcar c"]  # el primero, en el orden de :init


@pytest.mark.parametrize(
    ("accion_", "red", "error"),
    [
        (accion("()", "(assign (total) (cuenta))"), "((x))", "la función 'cuenta'"),
        (accion("(bind ?v (cuenta))", "(assign (total) ?v)"), "((x))", "la función 'cuenta'"),
        (accion("()", "(when (> (cuenta) 1) (hecho))"), "((x))", "la función 'cuenta'"),
        (accion("()", "(when (otro Alfa b) (hecho))"), "((x))", "el derivado 'otro'"),
        (
            "(:durative-action x :parameters () :duration (= ?duration (cuenta))"
            " :condition () :effect (at end (hecho)))",
            "((x))",
            "la función 'cuenta'",
        ),
        (
            "(:durative-action x :parameters () :duration (= ?duration 1)"
            " :condition (at start (otro Alfa ?y)) :effect (at end (hecho)))",
            "((x))",
            "el derivado 'otro'",
        ),
        (accion(), "((:!inline (> (cuenta) 1) (hecho)) (x))", ":!inline"),
    ],
)
def test_code_that_reads_the_state_elsewhere(accion_: str, red: str, error: str) -> None:
    with pytest.raises(UnsupportedFeatureError, match=f"todavía no se admite.*{error}"):
        lee(accion_, red)


def test_get_lunifiers_only_where_it_is_named() -> None:
    # Una función que no lo nombra se calcula al instanciar, sin estado; :PyInit, también.
    helper = "\nimport siadex\ndef ayuda():\n    return len(siadex.get_lunifiers(('p', None)))\n"
    with pytest.raises(PythonCodeError, match=r"\(oculta\) falla: .*solo se puede usar"):
        lee(accion("(> (oculta) 1)"), pyinit=helper)
    with pytest.raises(PythonCodeError, match=":PyInit falla: .*solo se puede usar"):
        lee(accion(), pyinit="import siadex; siadex.get_lunifiers(('p', None))")


def test_add_literal_is_not_supported_yet() -> None:
    # Solo si se llama: el dominio puede tenerlo en una función que no se usa.
    meter = "\nimport siadex\ndef meter():\n    siadex.add_literal(('p', 'b'))\n    return 1\n"
    assert lee(accion(), pyinit=meter) == ["x"]
    with pytest.raises(UnsupportedFeatureError, match="siadex.add_literal: cambia el estado"):
        lee(accion(), pyinit=meter + "meter()\n")


def test_get_lunifiers() -> None:
    code = PythonCode({}, spelling={"alfa": "Alfa"})
    facts: dict[str, list[tuple[str, ...]]] = {"p": [("alfa",), ("b",)], "q": [("alfa", "b")]}

    def lunifiers(pattern: object) -> list[list[object]]:
        return code.lunifiers(pattern, lambda predicate: facts.get(predicate, []))

    assert lunifiers(("P", None)) == [["Alfa"], ["b"]]
    assert lunifiers(["q", "ALFA", None]) == [["b"]]
    assert lunifiers(("p", "alfa")) == [[]]
    assert lunifiers(("p", "c")) == []
    assert lunifiers(("p", 3)) == []  # un número no es un objeto
    assert lunifiers(("p", None, None)) == []
    assert lunifiers(("r", None)) == []
    with pytest.raises(TypeError, match="tupla"):
        lunifiers("p")
    with pytest.raises(TypeError, match="no es un objeto"):
        lunifiers(("p", ["a"]))


def test_portfolio_with_code_that_reads_the_state() -> None:
    text = LEE.replace("ACCION", accion("(= (cuenta) 2)")).replace("RED", "((x))")
    domain = load_domain(parse_hpdl(text.replace("PYINIT", "pass")))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain lee) (:init (p Alfa) (p c))"
            " (:tasks-goal :tasks ((Leer))))"
        ),
        domain,
    )
    configs = [PRESETS["gbfs-tff-pref-tb"], PRESETS["gbfs-goalcount-rnd"]]
    result = solve(domain, problem, configs, time_limit=30, python=True)
    assert result.plan is not None


def test_code_that_reads_the_state_with_time() -> None:
    esperar = (
        "(:durative-action esperar :parameters () :duration (= ?duration 3) :condition ()"
        " :effect (at end (p b)))"
    )
    assert lee(accion("(= (cuenta) 2)") + esperar, "((esperar) (x))", "(p Alfa)") == [
        "esperar",
        "x",
    ]
    assert lee(accion("(= (cuenta) 2)") + esperar, "((x) (esperar))", "(p Alfa)") == []


NUMEROS = """
(define (domain numeros)
  (:requirements :typing :htn-expansion :fluents :durative-actions :conditional-effects
    :negative-preconditions)
  (:types sitio)
  (:constants casa campo - sitio)
  (:predicates (hecho))
  (:functions
    (doble ?n) { return 2 * ?n }
    (largo ?s ?n) { return len(?s) + ?n }
    (esfloat ?n) { return isinstance(?n, float) }
    (fijada ?n) { return ?n }
    (nivel)
    (lejos ?s - sitio)
    (total))
  ACCION
  (:action paso :parameters () :precondition () :effect (increase (nivel) 1))
  (:action fijar :parameters () :precondition () :effect (assign (fijada 1) 5))
  (:action comprobar :parameters () :precondition (= (total) 8) :effect (hecho))
  (:task Subir :parameters ()
    (:method sigue :precondition (and (bind ?n (nivel)) (< (doble ?n) 5))
      :tasks ((paso) (Subir)))
    (:method fin :precondition (and (bind ?n (nivel)) (>= (doble ?n) 5)) :tasks ()))
  (:task Probar :parameters () (:method m :precondition PRE :tasks RED)))
"""


def numeros_tarea(
    accion_: str = "", red: str = "((x))", pre: str = "()", lejos: float = 4
) -> HTNTask:
    text = NUMEROS.replace("ACCION", accion_).replace("RED", red).replace("PRE", pre)
    domain = load_domain(parse_hpdl(text))
    problem = load_problem(
        parse_hpdl(
            "(define (problem uno) (:domain numeros)"
            f" (:init (= (nivel) 0) (= (total) 0) (= (lejos campo) {lejos}))"
            " (:tasks-goal :tasks ((Probar))))"
        ),
        domain,
    )
    return HTNTask.from_grounding(ground_htn(domain, problem, True))


def numeros(accion_: str = "", red: str = "((x))", pre: str = "()", lejos: float = 4) -> list[str]:
    return resuelve(numeros_tarea(accion_, red, pre, lejos))


@pytest.mark.parametrize(
    ("accion_", "red", "pre", "plan"),
    [
        # Lo que liga bind a una variable numérica, como argumento de una función con código.
        # Con un valor que cambia, se calcula en la búsqueda: en un método…
        ("", "((Subir))", "()", ["paso", "paso", "paso"]),
        # … en una acción (con un objeto y un número como argumentos) …
        (accion("(and (bind ?n (nivel)) (= (largo casa ?n) 4))"), "((x))", "()", ["x"]),
        (accion("(and (bind ?n (nivel)) (= (largo casa ?n) 4))"), "((paso) (x))", "()", []),
        (
            accion("(and (bind ?n (nivel)) (= (largo casa ?n) 5))"),
            "((paso) (x))",
            "()",
            ["paso", "x"],
        ),
        # … y en una inline, con lo que liga ella o con lo que ligó su método al aplicarse.
        (
            accion(),
            "((paso) (:inline (and (bind ?m (nivel)) (< (doble ?m) 1)) ()) (x))",
            "()",
            [],
        ),
        (
            accion(),
            "((paso) (:inline (< (doble ?n) 1) ()) (x))",
            "(bind ?n (nivel))",
            ["paso", "x"],
        ),
        # Lo que liga un bind a partir de otro.
        (accion("(and (bind ?n (nivel)) (bind ?m (doble ?n)) (< ?m 1))"), "((x))", "()", ["x"]),
        (accion("(and (bind ?n (nivel)) (bind ?m (doble ?n)) (< ?m 1))"), "((paso) (x))", "()", []),
        # Con un valor fijo, se calcula al instanciar; también en un efecto.
        (accion("(and (bind ?d (lejos campo)) (< (doble ?d) 9))"), "((x))", "()", ["x"]),
        (accion("(and (bind ?n 0.00001) (= (esfloat ?n) 1))"), "((x))", "()", ["x"]),
        (
            accion("(bind ?d (lejos campo))", "(assign (total) (doble ?d))"),
            "((x) (comprobar))",
            "()",
            ["x", "comprobar"],
        ),
        # Sin código, en una expresión del efecto.
        (
            accion("(bind ?d (lejos campo))", "(assign (total) (+ ?d 4))"),
            "((x) (comprobar))",
            "()",
            ["x", "comprobar"],
        ),
    ],
)
def test_bind_variables_as_arguments(accion_: str, red: str, pre: str, plan: list[str]) -> None:
    assert numeros(accion_, red, pre) == plan


def test_bind_variables_as_arguments_where_they_are_computed() -> None:
    fijo = accion("(and (bind ?d (lejos campo)) (< (doble ?d) 9))")
    task = numeros_tarea(fijo)
    assert task.control is None or "x" not in task.control.formulas  # al instanciar
    assert numeros(fijo, lejos=5) == []
    cambia = accion("(and (bind ?n (nivel)) (< (doble ?n) 9))")
    task = numeros_tarea(cambia, "((paso) (x))")
    assert task.control is not None and "x" in task.control.formulas  # en la búsqueda
    assert [term.function for term in task.variables] == ["nivel"]


def test_code_that_reads_the_state_compared_with_what_changes() -> None:
    sube = "(:action sube :parameters () :precondition () :effect (increase (total) 5))"
    assert lee(accion("(< (cuenta) (total))") + sube, "((sube) (x))") == ["sube", "x"]
    assert lee(accion("(< (cuenta) (total))") + sube, "((x) (sube))") == []


@pytest.mark.parametrize(
    ("accion_", "red", "pre", "error"),
    [
        (
            accion("(bind ?n (nivel))", "(assign (total) (doble ?n))"),
            "((paso) (x))",
            "()",
            r"\(doble \(nivel\)\), una función con código con un argumento que cambia",
        ),
        (
            accion("(bind ?n (nivel))", "(when (< (doble ?n) 1) (hecho))"),
            "((paso) (x))",
            "()",
            r"\(doble \(nivel\)\)",
        ),
        (
            "(:durative-action x :parameters () :duration (= ?duration 1)"
            " :condition (at start (and (bind ?n (nivel)) (< (doble ?n) 5)))"
            " :effect (at end (hecho)))",
            "((paso) (x))",
            "()",
            r"\(doble \(nivel\)\)",
        ),
        (accion(), "((:!inline (< (doble ?n) 1) (hecho)))", "(bind ?n (nivel))", ":!inline"),
        (accion("(and (bind ?n (nivel)) (< (fijada ?n) 1))"), "((x))", "()", "asigna 'fijada'"),
        (
            accion("(and (bind ?n 1) (< (fijada ?n) 1))"),
            "((fijar) (x))",
            "()",
            "alguna acción asigna",
        ),
        (accion("(bind ?n 1)", "(assign (doble ?n) 3)"), "((x))", "()", "asignar 'doble'"),
    ],
)
def test_bind_variables_as_arguments_elsewhere(
    accion_: str, red: str, pre: str, error: str
) -> None:
    with pytest.raises(UnsupportedFeatureError, match=f"todavía no se admite.*{error}"):
        numeros(accion_, red, pre)


FORMAS = """
(define (domain formas)
  (:requirements :typing :htn-expansion :derived-predicates :negative-preconditions
    :disjunctive-preconditions :universal-preconditions :conditional-effects :equality)
  (:types obj)
  (:constants a b c d - obj)
  (:predicates (p ?x - obj) (rel ?x ?y - obj) (enlazado ?x - obj) (hecho))
  (:derived (rel ?x ?y - obj) { pass })
  (:derived (enlazado ?x - obj) (rel ?x d))
  (:action o :parameters () :precondition (or (rel a ?y) (rel ?y a)) :effect (hecho))
  (:action i :parameters (?x - obj) :precondition (imply (p ?x) (rel ?x ?z)) :effect (hecho))
  (:action f :parameters () :precondition (forall (?z - obj) (rel ?z b)) :effect (hecho))
  (:action w :parameters () :precondition ()
    :effect (forall (?z - obj) (when (rel ?z ?z) (hecho))))
  (:action marcar :parameters (?y - obj) :precondition () :effect (p ?y))
  (:task Igual :parameters ()
    (:method m :precondition (and (= ?w c) (rel ?w ?v)) :tasks ((marcar ?v))))
  (:task Permutar :parameters ()
    (:method m :precondition () :tasks < (marcar ?k) (:inline (rel b ?k) ()) >)))
"""


def test_how_derived_predicates_with_code_are_queried() -> None:
    domain = load_domain(parse_hpdl(FORMAS))
    problem = load_problem(
        parse_hpdl("(define (problem uno) (:domain formas) (:tasks-goal :tasks ((Igual))))"),
        domain,
    )
    patterns = _Patterns(frozenset({"rel"}))
    patterns.collect(domain, problem)
    # None: libre; "": ligado (a cada objeto de su tipo); un nombre: esa constante.
    assert set(patterns.found) == {
        ("rel", ("a", None)),  # or: cada rama por su lado
        ("rel", (None, "a")),
        ("rel", ("", None)),  # imply: ?x es de la acción, ?z libre; = liga ?w
        ("rel", ("", "b")),  # forall
        ("rel", ("", "")),  # when dentro de un forall
        ("rel", ("", "d")),  # un derivado sin código: su cabeza está ligada
        ("rel", ("b", "")),  # < >: en el orden escrito, marcar liga ?k
        ("rel", ("b", None)),  # y también si la inline va primera
    }


def test_python_code_details() -> None:
    code = PythonCode(
        {
            "barra": ((), r'return len("a\"?b")'),  # \" dentro de una cadena
            "suelta": (("?x",), "?y = 2\nreturn ?y"),  # ?y no es un parámetro: se queda y
            "meter": ((), "import siadex\nsiadex.add_literal(('p', 'b'))\nreturn 1"),
        },
        derived={"meter2": (("?x",), "import siadex\nsiadex.add_literal(('p', ?x))")},
    )
    assert code[("barra", ())] == 4
    assert code[("suelta", ("a",))] == 2
    assert len(code) == 2 and set(code) == {("barra", ()), ("suelta", ("a",))}
    with pytest.raises(KeyError):
        code[("otra", ())]
    with pytest.raises(UnsupportedFeatureError, match="add_literal"):
        code[("meter", ())]
    with pytest.raises(UnsupportedFeatureError, match="add_literal"):
        code.call_derived("meter2", ("b",))
    clash = PythonCode({"x": ((), "return 1")}, derived={"x": ((), "return True")})
    with pytest.raises(PythonCodeError, match="'x' es a la vez una función y un derivado"):
        clash.compile()
