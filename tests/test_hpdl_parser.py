"""Fase 1 de HPDL: cada construcción del lenguaje en el documento JSON, y sus errores."""

from typing import Any

import pytest

from pyplanner.errors import PDDLSyntaxError
from pyplanner.hpdl.parser import HPDL_SCHEMA_VERSION, parse_hpdl

DOMAIN = """
; Un dominio con casi todo HPDL.
(define (domain Reparto)
  (:requirements :typing :fluents :htn-expansion :durative-actions :derived-predicates
                 :negative-preconditions :metatags)
  (:customization (= :time-unit :minutes) (= :time-format "%d/%m/%Y %H:%M:%S"))
  (:PyInit { BASE = 10 })
  (:types Camión Furgoneta - vehículo vehículo sitio - object)
  (:constants Almacén - sitio)
  (:predicates (en ?v - vehículo ?s - sitio) (libre ?v - vehículo) (vecino ?a ?b - sitio))
  (:functions
    (distancia ?a ?b - sitio)
    (coste ?a ?b) { return BASE * 2 }
    (posición ?v - vehículo) - sitio)
  (:derived (cerca ?a ?b - sitio) (< (distancia ?a ?b) 5))
  (:derived (par ?x) { ?x.append(2); return 1 })
  (:action ir
    :parameters (?v - vehículo ?a ?b - sitio)
    :meta ((:tag prettyprint "?v va de ?a a ?b") (:tag coste "bajo"))
    :precondition (and (en ?v ?a) (!= ?a ?b) (bind ?d (distancia ?a ?b)) (> ?d 0))
    :effect (and (not (en ?v ?a)) (en ?v ?b) (:maintain (libre ?v))))
  (:action soltar
    :parameters (?v - vehículo)
    :precondition ()
    :effect (not (:maintain (libre ?v))))
  (:durative-action conducir
    :parameters (?v - vehículo ?a ?b - sitio)
    :duration (= ?duration (* 2 (:sqrt (distancia ?a ?b))))
    :condition (and (en ?v ?a) (between at start and at end (libre ?v)) (at 3 (vecino ?a ?b)))
    :effect (and (at start (not (en ?v ?a))) (at end (en ?v ?b)) (at 4 (libre ?v))))
  (:task Llevar
    :parameters (?v - vehículo ?b - sitio)
    :meta ((:tag nota "con corte"))
    (! (:method ya
         :precondition (en ?v ?b)
         :tasks ())
       (:method directo
         :meta ((:tag nota "un paso"))
         :precondition (! (:sortby ?d :asc (and (en ?v ?a - sitio) (bind ?d (distancia ?a ?b)))))
         :tasks ((ir ?v ?a ?b) !(soltar ?v)))))
  (:task Repartir
    :parameters ()
    (:random
      (:method en-paralelo
        :tasks [ (Llevar Camión1 Almacén) (Llevar Furgo1 Almacén) ])
      (:method en-cualquier-orden
        :tasks < (>= ?start 10) (Llevar Camión1 Almacén) (Llevar Furgo1 Almacén) >)
      (:method con-tiempo
        :tasks ((and (>= ?start 3) (<= ?end 50))
                (:inline (:print "empieza" ?x) (assign (posición Camión1) Almacén))
                (:!inline (libre Camión1) ())
                (:achieve (en Camión1 Almacén))
                [ (Llevar Camión1 Almacén) ]))))
)
"""

PROBLEM = """
(define (problem Día-1) (:domain Reparto)
  (:customization (= :time-start "01/01/2026 08:00:00") (= :time-horizon-relative 600))
  (:objects Camión1 - Camión Furgo1 - Furgoneta Peña - sitio)
  (:init
    (en Camión1 Peña)
    (= (distancia Peña Almacén) 9)
    (at 30 (libre Furgo1))
    (at "01/01/2026 09:00:00" (libre Camión1))
    (between 10 and 20 (vecino Peña Almacén))
    (between "01/01/2026 08:00:00" and "01/01/2026 18:00:00" and every 840 (libre Furgo1)))
  (:tasks-goal
    :meta ((:tag nota "el reparto del día"))
    :tasks [ (Repartir) (Llevar Furgo1 ?destino) ])
  (:goal (en Camión1 Almacén)))
"""


@pytest.fixture(scope="module")
def domain() -> dict[str, Any]:
    return parse_hpdl(DOMAIN, "reparto.hpdl", locations=False)


@pytest.fixture(scope="module")
def problem() -> dict[str, Any]:
    return parse_hpdl(PROBLEM, "dia-1.hpdl", locations=False)


def task(domain: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in domain["tasks"] if t["name"] == name)


def method(domain: dict[str, Any], task_name: str, name: str) -> dict[str, Any]:
    return next(m for m in task(domain, task_name)["methods"] if m["name"] == name)


def test_header_and_sections(domain: dict[str, Any]) -> None:
    assert domain["version"] == HPDL_SCHEMA_VERSION
    assert (domain["kind"], domain["language"], domain["name"]) == ("domain", "hpdl", "reparto")
    assert ":htn-expansion" in domain["requirements"]
    assert domain["customization"] == {"time_unit": "minutes", "time_format": "%d/%m/%Y %H:%M:%S"}
    assert domain["pyinit"].strip() == "BASE = 10"


def test_names_keep_their_spelling(domain: dict[str, Any], problem: dict[str, Any]) -> None:
    # Se identifican sin mayúsculas en ASCII, y la grafía declarada queda en "spelling".
    assert [t["name"] for t in domain["types"]][:2] == ["camión", "furgoneta"]
    assert domain["spelling"]["camión"] == "Camión"
    assert domain["spelling"]["llevar"] == "Llevar"
    assert "ir" not in domain["spelling"]
    assert problem["spelling"]["peña"] == "Peña"
    assert problem["spelling"]["día-1"] == "Día-1"


def test_functions_with_code_and_object_type(domain: dict[str, Any]) -> None:
    functions = {f["name"]: f for f in domain["functions"]}
    assert "code" not in functions["distancia"]
    assert functions["coste"]["code"].strip() == "return BASE * 2"
    assert functions["posición"]["type"] == "sitio"


def test_derived_with_formula_or_code(domain: dict[str, Any]) -> None:
    formula, code = domain["derived"]
    assert formula["condition"]["op"] == "compare"
    assert "code" in code and "condition" not in code


def test_action_meta_and_hpdl_formulas(domain: dict[str, Any]) -> None:
    ir = domain["actions"][0]
    assert ir["meta"][0] == {"name": "prettyprint", "text": "?v va de ?a a ?b"}
    pre = ir["precondition"]["args"]
    assert pre[1] == {"op": "!=", "args": ["?a", "?b"]}
    assert pre[2]["op"] == "bind" and pre[2]["variable"] == "?d"
    assert pre[2]["value"]["op"] == "fluent"
    assert ir["effect"]["args"][2] == {
        "op": "maintain",
        "arg": {"op": "atom", "predicate": "libre", "args": ["?v"]},
    }
    assert domain["actions"][1]["effect"]["op"] == "release"


def test_durative_action(domain: dict[str, Any]) -> None:
    conducir = domain["durative_actions"][0]
    duration = conducir["duration"][0]["value"]
    assert duration["args"][1]["op"] == "sqrt"
    implicit, between, at_time = conducir["condition"]["args"]
    assert implicit["op"] == "at-start" and implicit["implicit"] is True
    assert between["op"] == "between"
    assert (between["from"], between["to"]) == ("at-start", "at-end")
    assert at_time["op"] == "at-time" and at_time["time"] == {"op": "num", "value": 3.0}
    assert conducir["effect"]["args"][2]["op"] == "at-time"


def test_task_with_cut_methods_and_meta(domain: dict[str, Any]) -> None:
    llevar = task(domain, "llevar")
    assert llevar["cut"] is True and "random" not in llevar
    assert llevar["meta"] == [{"name": "nota", "text": "con corte"}]
    assert [m["name"] for m in llevar["methods"]] == ["ya", "directo"]
    assert method(domain, "llevar", "ya")["network"] == {"kind": "sequence", "children": []}


def test_precondition_cut_sortby_and_typed_variables(domain: dict[str, Any]) -> None:
    pre = method(domain, "llevar", "directo")["precondition"]
    assert pre["op"] == "cut"
    sortby = pre["arg"]
    assert sortby["op"] == "sortby" and sortby["keys"] == [{"variable": "?d", "order": "asc"}]
    atom = sortby["arg"]["args"][0]
    assert atom["args"] == ["?v", {"variable": "?a", "type": "sitio"}]


def test_sequence_with_immediate_task(domain: dict[str, Any]) -> None:
    network = method(domain, "llevar", "directo")["network"]
    assert network["kind"] == "sequence"
    first, second = network["children"]
    assert first == {"kind": "task", "name": "ir", "args": ["?v", "?a", "?b"]}
    assert second["name"] == "soltar" and second["immediate"] is True


def test_random_parallel_and_permutation(domain: dict[str, Any]) -> None:
    repartir = task(domain, "repartir")
    assert repartir["random"] is True and "cut" not in repartir
    parallel = method(domain, "repartir", "en-paralelo")["network"]
    assert parallel["kind"] == "parallel" and len(parallel["children"]) == 2
    permutation = method(domain, "repartir", "en-cualquier-orden")["network"]
    assert permutation["kind"] == "permutation"
    assert permutation["constraints"] == [
        {"variable": "start", "comparator": ">=", "value": {"op": "num", "value": 10.0}}
    ]
    assert [c["args"][0] for c in permutation["children"]] == ["camión1", "furgo1"]


def test_time_constraints_inline_and_achieve(domain: dict[str, Any]) -> None:
    network = method(domain, "repartir", "con-tiempo")["network"]
    assert [c["variable"] for c in network["constraints"]] == ["start", "end"]
    inline, cut, achieve, block = network["children"]
    assert inline["kind"] == "inline" and "cut" not in inline
    assert inline["condition"]["op"] == "print"
    assert inline["condition"]["args"] == [{"text": "empieza"}, "?x"]
    assert inline["effect"]["op"] == "assign"
    assert cut["kind"] == "inline" and cut["cut"] is True and "effect" not in cut
    assert achieve["kind"] == "achieve"
    assert block["kind"] == "parallel"


def test_problem(problem: dict[str, Any]) -> None:
    assert (problem["kind"], problem["domain"]) == ("problem", "reparto")
    assert problem["customization"]["time_start"] == {"date": "01/01/2026 08:00:00"}
    init = problem["init"]
    assert init[2] == {
        "op": "at",
        "time": 30.0,
        "literal": {"op": "atom", "predicate": "libre", "args": ["furgo1"]},
    }
    assert init[3]["time"] == {"date": "01/01/2026 09:00:00"}
    assert init[4] == {
        "op": "between",
        "from": 10.0,
        "to": 20.0,
        "literal": {"op": "atom", "predicate": "vecino", "args": ["peña", "almacén"]},
    }
    assert init[5]["every"] == 840.0 and init[5]["from"] == {"date": "01/01/2026 08:00:00"}
    goal = problem["tasks_goal"]
    assert goal["kind"] == "parallel"
    assert goal["children"][1]["args"] == ["furgo1", "?destino"]
    assert problem["tasks_goal_meta"] == [{"name": "nota", "text": "el reparto del día"}]
    assert problem["goal"]["predicate"] == "en"


def test_locations_point_to_the_source() -> None:
    document = parse_hpdl(DOMAIN, "reparto.hpdl")
    network = next(t for t in document["tasks"] if t["name"] == "llevar")["methods"][1]["network"]
    assert network["children"][0]["loc"] == {"line": 40, "column": 18}


def wrap(body: str) -> str:
    return f"(define (domain d) (:requirements :htn-expansion) {body})"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("(define (domain d) (:requirements :disjuntive-preconditions))", "disjunctive"),
        (wrap("(:task t :parameters () (:method m :precondition ()))"), "falta :tasks"),
        (wrap("(:task t :parameters () (:method m :tasks (! (:inline () ()) (a))))"), None),
        (wrap("(:task t :parameters () (:method m :tasks ((a) ! [ (b) ])))"), "'!' solo"),
        (wrap("(:task t :parameters () (:method m :tasks ((a) < (b) (c))))"), "'<' sin su '>'"),
        (wrap("(:task t :parameters () (:method m :tasks ((a) foo)))"), "no 'foo'"),
        (wrap("(:task t :parameters () (:method m :tasks ((:inline (p)))))"), ":inline"),
        (wrap("(:action a :parameters () :duration (= ?duration 5) :effect (p))"), "durative"),
        (wrap("(:predicates (p ?x)) (:functions { return 1 })"), "detrás de la declaración"),
        (wrap("(:action a :parameters () :precondition (p 3) :effect ())"), "números"),
        (wrap("(:action a :parameters () :precondition [p] :effect ())"), "bloque \\[ \\]"),
        (wrap('(:action a :parameters () :precondition ("p") :effect ())'), "cadena"),
        (wrap("(:customization (= :time-unit :weeks))"), "unidad de tiempo"),
        (wrap("(:goal (p))"), "sección desconocida"),
    ],
)
def test_syntax_errors(text: str, message: str | None) -> None:
    if message is None:
        parse_hpdl(text)  # un ! dentro de una secuencia, delante de una inline: es válido
        return
    with pytest.raises(PDDLSyntaxError, match=message):
        parse_hpdl(text)


def test_problem_needs_a_task_network() -> None:
    with pytest.raises(PDDLSyntaxError, match="falta la red objetivo"):
        parse_hpdl("(define (problem p) (:domain d) (:objects) (:init) (:goal (p)))")


def test_latin1_files_are_read(tmp_path: Any) -> None:
    from pyplanner.hpdl.parser import parse_hpdl_file

    path = tmp_path / "d.hpdl"
    path.write_bytes(wrap("(:predicates (señal))").encode("latin-1"))
    assert parse_hpdl_file(path)["predicates"][0]["name"] == "señal"
