"""Grounding jerárquico: tareas compuestas, métodos, inlines y redes instanciadas."""

from typing import Any

import pytest

from pyplanner.errors import UnsupportedFeatureError
from pyplanner.grounding.htn import (
    EMPTY,
    ROOT,
    GroundInlineLeaf,
    GroundPermutation,
    GroundSequence,
    GroundTaskLeaf,
    HTNGrounding,
    ground_htn,
    lower_formula,
    permutation,
    sequence,
)
from pyplanner.grounding.numeric import evaluate
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import (
    And,
    Comparison,
    Domain,
    FluentTerm,
    Not,
    Problem,
    TypeTest,
    VariableValue,
)
from tests.catalog import HTN_COLLECTIONS, translated_htn, translated_htn_problems
from tests.test_hpdl_corpus import KNOWN, load_pair

DOMAIN = """
(define (domain Obra)
  (:requirements :typing :negative-preconditions :disjunctive-preconditions :equality :fluents
                 :htn-expansion)
  (:types sitio pieza - object Patio - sitio)
  (:predicates (en ?p - pieza ?s - sitio) (unido ?a ?b - sitio) (montada ?p - pieza) (lista)
               (aviso))
  (:functions (peso ?p - pieza) (carga))
  (:action mover
    :parameters (?p - pieza ?a ?b - sitio)
    :precondition (and (en ?p ?a) (unido ?a ?b))
    :effect (and (not (en ?p ?a)) (en ?p ?b)))
  (:action montar
    :parameters (?p - pieza ?s - sitio)
    :precondition (and (en ?p ?s) (bind ?w (peso ?p)) (< ?w 10))
    :effect (and (montada ?p) (lista) (increase (carga) (peso ?p))))
  (:action nada :parameters () :precondition () :effect ())
  (:task llevar
    :parameters (?p - pieza ?b - sitio)
    (:method ya :precondition (en ?p ?b) :tasks ((nada)))
    (:method paso :precondition (and (en ?p ?a) (unido ?a ?b)) :tasks ((mover ?p ?a ?b))))
  (:task colocar
    :parameters (?p - pieza)
    (! (:method aqui :precondition (en ?p ?s) :tasks ((montar ?p ?s)))
       (:method lejos :tasks ((llevar ?p ?s) !(montar ?p ?s)))))
  (:task todo
    :parameters (?a ?b - pieza)
    (:method ambas :tasks < (colocar ?a) (colocar ?b) >)
    (:method marcar
      :tasks ((:inline (and (bind ?k (peso ?a)) (> ?k 1) (< (carga) 100)) (increase (carga) ?k))
              (:!inline (lista) (aviso))
              [ (colocar ?a) (colocar ?b) ])))
  (:task sobra :parameters (?p - pieza) (:method m :tasks ((montar ?p ?s))))
)
"""

PROBLEM = """
(define (problem Lunes) (:domain Obra)
  (:objects A B C - sitio P - Patio V1 V2 - pieza)
  (:init (en V1 A) (unido A B) (unido B C) (= (peso V1) 3) (= (peso V2) 20) (= (carga) 0))
  (:tasks-goal :tasks ((todo V1 ?x))))
"""


def load(domain_text: str = DOMAIN, problem_text: str = PROBLEM) -> tuple[Domain, Problem]:
    domain = load_domain(parse_hpdl(domain_text))
    return domain, load_problem(parse_hpdl(problem_text), domain)


@pytest.fixture(scope="module")
def grounding() -> HTNGrounding:
    return ground_htn(*load())


def action(grounding: HTNGrounding, name: str, *args: str) -> Any:
    found = [a for a in grounding.task.actions if a.name == name and a.args == args]
    assert len(found) == 1, (name, args, found)
    return found[0]


def methods(grounding: HTNGrounding, task: str, *args: str) -> list[tuple[str, tuple[str, ...]]]:
    """Los métodos de una tarea instanciada: (nombre, argumentos de su acción)."""
    return [
        (grounding.instances[i].name, grounding.task.actions[i].args)
        for i in grounding.methods[(task, args)]
    ]


def test_root_keeps_only_realizable_bindings(grounding: HTNGrounding) -> None:
    # ?x = V2 no sirve: V2 no está en ningún sitio y pesa demasiado para montarla.
    assert methods(grounding, ROOT) == [("goal", ("v1",))]
    (root,) = grounding.methods[grounding.root]
    assert grounding.instances[root].network == GroundTaskLeaf(("todo", ("v1", "v1")))


def test_methods_in_written_order_with_their_bindings(grounding: HTNGrounding) -> None:
    # lejos liga ?s solo por sus subtareas: los sitios a los que se puede llevar V1. Y también
    # P, aunque no se pueda llevar allí: colocar tiene corte de métodos, y un método cuya
    # precondición se cumple descarta los siguientes aunque su red no se pueda realizar.
    assert methods(grounding, "colocar", "v1") == [
        ("aqui", ("v1", "a")),
        ("aqui", ("v1", "b")),
        ("aqui", ("v1", "c")),
        ("lejos", ("v1", "a")),
        ("lejos", ("v1", "b")),
        ("lejos", ("v1", "c")),
        ("lejos", ("v1", "p")),
    ]
    assert [name for name, _ in methods(grounding, "todo", "v1", "v1")] == ["ambas", "marcar"]


def test_unreachable_tasks_are_pruned(grounding: HTNGrounding) -> None:
    names = {a.name for a in grounding.task.actions}
    assert not any(name.startswith("sobra") for name in names)
    assert ("colocar", ("v2",)) not in grounding.methods
    assert not any(key[1][:1] == ("v2",) for key in grounding.primitive)


def test_networks(grounding: HTNGrounding) -> None:
    by_name = {
        (inst.name, grounding.task.actions[i].args): inst.network
        for i, inst in grounding.instances.items()
    }
    colocar = GroundTaskLeaf(("colocar", ("v1",)))
    assert by_name[("ambas", ("v1", "v1"))] == GroundPermutation((colocar, colocar))
    assert by_name[("lejos", ("v1", "b"))] == GroundSequence(
        (GroundTaskLeaf(("llevar", ("v1", "b"))), GroundTaskLeaf(("montar", ("v1", "b")), True))
    )
    # [ ] es una secuencia, y la secuencia anidada se aplana.
    marcar = by_name[("marcar", ("v1", "v1"))]
    assert isinstance(marcar, GroundSequence)
    assert [type(child) for child in marcar.children] == [
        GroundInlineLeaf,
        GroundInlineLeaf,
        GroundTaskLeaf,
        GroundTaskLeaf,
    ]
    assert by_name[("ya", ("v1", "a"))] == GroundTaskLeaf(("nada", ()))


def test_actions_methods_and_inlines(grounding: HTNGrounding) -> None:
    nada = action(grounding, "nada")  # sin efectos, pero hace falta para realizar llevar
    assert grounding.primitive[("nada", ())] == (nada.index,)
    assert nada.cost == 1 and grounding.is_step(nada)
    method = action(grounding, "colocar@lejos", "v1", "b")
    assert method.cost == 0 and not grounding.is_step(method)
    assert not method.add_facts and not method.del_facts
    inline = action(grounding, "todo@marcar@0", "v1", "v1")
    assert inline.index in grounding.inlines and inline.cost == 0
    assert not grounding.is_step(inline)
    # La variable numérica de la inline se sustituye por su expresión en el efecto: el peso
    # de V1, que es estático.
    (increase,) = inline.numeric
    assert increase.op == "increase" and evaluate(increase.value, [0.0]) == 3
    # :!inline nunca falla: sin precondición y con el efecto condicionado.
    never_fails = action(grounding, "todo@marcar@1", "v1", "v1")
    assert not never_fails.pre_facts and len(never_fails.conditional) == 1


def test_typed_variable_narrows_the_parameter() -> None:
    text = DOMAIN.replace("(en ?p ?s) :tasks ((montar", "(en ?p ?s - Patio) :tasks ((montar")
    problem = PROBLEM.replace("(en V1 A)", "(en V1 A) (en V1 P)")
    grounding = ground_htn(*load(text, problem))
    aqui = [args for name, args in methods(grounding, "colocar", "v1") if name == "aqui"]
    assert aqui == [("v1", "p")]


def test_search_control_is_applied(grounding: HTNGrounding) -> None:
    # El corte de métodos y :sortby (en el Taller) se aplican: sin notas.
    assert not grounding.task.notes and grounding.control is None
    from tests.test_hpdl_loader import DOMAIN as TALLER
    from tests.test_hpdl_loader import PROBLEM as LUNES

    taller = ground_htn(*load(TALLER, LUNES))
    assert not taller.task.notes
    assert taller.control is not None and taller.control.method_tasks


AVISOS = """
(define (domain Avisos)
  (:requirements :typing :htn-expansion :conditional-effects)
  (:types sitio)
  (:predicates (abierto ?s - sitio) (avisado ?s - sitio) (cerca ?s - sitio ?t - sitio))
  (:action avisar :parameters (?s - sitio) :precondition ()
    :effect (when (! (abierto ?s)) (avisado ?s)))
  (:action avisar-cerca :parameters (?s - sitio) :precondition ()
    :effect (when (! (cerca ?s ?t)) (avisado ?t)))
  (:task Notificar :parameters (?s - sitio)
    (:method uno :precondition () :tasks ((avisar ?s))))
  (:task Repartir :parameters ()
    (:method uno :precondition () :tasks ((:inline () (when (abierto ?s) (avisado ?s)))))))
"""

AVISOS_HOY = """
(define (problem Hoy) (:domain Avisos) (:objects S1 S2 - sitio) (:init (abierto S1) (cerca S1 S2))
  (:tasks-goal :tasks ((Notificar S1) (avisar-cerca S1) (Repartir))))
"""


def test_search_control_in_a_conditional_effect_is_applied() -> None:
    grounding = ground_htn(*load(AVISOS, AVISOS_HOY))
    assert grounding.task.notes == ()
    # Solo el when que liga variables propias (?t) con un corte se aplica en la búsqueda; sus
    # efectos, aparte, son para la composición relajada.
    assert grounding.control is not None
    assert set(grounding.control.whens) == {"avisar-cerca"}
    (index,) = grounding.when_effects
    assert grounding.task.actions[index].name == "avisar-cerca"
    assert grounding.task.actions[index].conditional == ()


def test_variables_of_a_when_condition_are_its_own() -> None:
    domain, _ = load(AVISOS, AVISOS_HOY)
    cerca = next(a for a in domain.actions if a.name == "avisar-cerca")
    assert [p.name for p in cerca.effect.variables] == ["?t"]  # type: ignore[union-attr]
    assert [p.types for p in cerca.effect.variables] == [("sitio",)]  # type: ignore[union-attr]
    # En una inline, tampoco son variables del método.
    (repartir,) = (t for t in domain.tasks if t.name == "repartir")
    assert repartir.methods[0].variables == ()


IGUALDAD = """
(define (domain Igualdad)
  (:requirements :typing :htn-expansion :fluents)
  (:types obj)
  (:predicates (objeto ?x - obj))
  (:functions (valor ?x - obj) (ultimo))
  (:action es :parameters (?x - obj) :precondition () :effect ())
  (:task Leer :parameters ()
    (:method igual :precondition (and (bind ?v (ultimo)) (objeto ?x) (= (valor ?x) ?v))
      :tasks ((es ?x)))
    (:method distinto :precondition (and (bind ?v (ultimo)) (objeto ?x) (!= ?v (valor ?x)))
      :tasks ((es ?x)))))
"""


def test_equality_with_a_number_bound_by_bind_is_numeric() -> None:
    # Sin :equality: con una función numérica a un lado, = y != comparan números.
    domain = load_domain(parse_hpdl(IGUALDAD))
    (leer,) = domain.tasks
    conditions = [m.precondition for m in leer.methods]
    igual, distinto = (c.args[2] for c in conditions if isinstance(c, And))
    assert isinstance(igual, Comparison) and igual.comparator == "="
    assert isinstance(igual.right, VariableValue) and igual.right.variable.name == "?v"
    assert isinstance(distinto, Not) and isinstance(distinto.arg, Comparison)


@pytest.mark.parametrize(
    ("effect", "message"),
    [
        ("(forall (?u - sitio) (when (! (cerca ?u ?t)) (avisado ?t)))", "dentro de un forall"),
        ("(when (cerca ?s ?t - sitio) (avisado ?t))", None),
        ("(when (abierto ?s - sitio) (avisado ?s))", "variable con tipo"),
    ],
)
def test_when_with_own_variables_not_yet_supported(effect: str, message: str | None) -> None:
    old = "(when (! (cerca ?s ?t)) (avisado ?t))"
    assert old in AVISOS
    text = AVISOS.replace(old, effect)
    if message is None:
        ground_htn(*load(text, AVISOS_HOY))
        return
    with pytest.raises(UnsupportedFeatureError, match=message):
        ground_htn(*load(text, AVISOS_HOY))


def test_bind_of_a_number_is_substituted() -> None:
    domain, _ = load()
    montar = next(a for a in domain.actions if a.name == "montar")
    tests: list[TypeTest] = []
    lowered = lower_formula(montar.precondition, {}, tests)
    comparisons = [arg for arg in lowered.args if isinstance(arg, Comparison)]  # type: ignore[union-attr]
    assert len(comparisons) == 1
    assert isinstance(comparisons[0].left, FluentTerm)
    assert comparisons[0].left.function == "peso"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # La ?k que liga una inline, en otra inline.
        (("(:!inline (lista) (aviso))", "(:!inline (> ?k 0) (aviso))"), "variable numérica"),
        (("(en ?p ?s) :tasks ((montar", "(or (en ?p ?s - Patio) (lista)) :tasks ((montar"), "or"),
    ],
)
def test_not_yet_supported(change: tuple[str, str], message: str) -> None:
    old, new = change
    assert old in DOMAIN
    text = DOMAIN.replace(old, new)
    with pytest.raises(UnsupportedFeatureError, match=message):
        ground_htn(*load(text))


def test_problem_without_goal_network() -> None:
    from dataclasses import replace

    domain, problem = load()
    with pytest.raises(UnsupportedFeatureError, match="red objetivo"):
        ground_htn(domain, replace(problem, tasks_goal=None))


def test_network_normalization() -> None:
    a = GroundTaskLeaf(("a", ()))
    b = GroundTaskLeaf(("b", ()))
    c = GroundTaskLeaf(("c", ()), True)
    assert sequence([]) == EMPTY
    assert sequence([a]) == a
    assert sequence([a, EMPTY, sequence([b, c])]) == GroundSequence((a, b, c))
    assert permutation([EMPTY]) == EMPTY
    assert permutation([b]) == b
    assert permutation([c, permutation([b, a])]) == permutation([a, b, c])
    assert permutation([b, a]) == permutation([a, b])


#: Colecciones del catálogo demasiado grandes para instanciarlas en los tests:
#:
#: * freecell da unas 138 000 acciones (unos 25 s); monroe, unas 117 000 (unos 21 s cada una
#:   de las cuatro); snake de 2023, unas 456 000 (más de 2 minutos);
#: * minecraft no cabe en memoria: sus métodos reciben el destino de quien los llama, y de abajo
#:   arriba se prueban todos los destinos.
TOO_BIG = frozenset(
    {
        "ipc-2020-htn-total-order/freecell-learned-ecai-16",
        "ipc-2020-htn-total-order/minecraft-player",
        "ipc-2020-htn-total-order/minecraft-regular",
        "ipc-2020-htn-partial-order/monroe-fully-observable",
        "ipc-2020-htn-partial-order/monroe-partially-observable",
        "ipc-2020-htn-total-order/monroe-fully-observable",
        "ipc-2020-htn-total-order/monroe-partially-observable",
        "ipc-2023-htn-total-order/snake",
    }
)


def test_catalog_collections() -> None:
    grounded = 0
    for collection, name, domain_text, text in translated_htn_problems(translated_htn()):
        if collection in KNOWN or collection in TOO_BIG:
            continue
        where = f"{collection}/{name}"
        grounding = ground_htn(*load_pair(domain_text, text, where))
        assert grounding.methods.get(grounding.root), where
        assert grounding.primitive, where
        grounded += 1
    assert grounded == HTN_COLLECTIONS - len(KNOWN) - len(TOO_BIG)


CAMINO = """
(define (domain Camino)
  (:requirements :typing :negative-preconditions :equality :htn-expansion)
  (:types sitio color - object)
  (:constants rojo azul verde - color)
  (:predicates (enlace ?a ?b - sitio) (en ?a - sitio) (pintado ?a - sitio ?c - color))
  (:action mover
    :parameters (?a ?b - sitio)
    :precondition (and (en ?a) (enlace ?a ?b))
    :effect (and (not (en ?a)) (en ?b)))
  (:action pintar
    :parameters (?a - sitio ?c - color)
    :precondition (en ?a)
    :effect (pintado ?a ?c))
  (:task ir
    :parameters (?desde ?hasta - sitio)
    (:method llegado :precondition (= ?desde ?hasta) :tasks ())
    (:method paso
      :precondition (and (!= ?desde ?hasta) (enlace ?desde ?n))
      :tasks ((mover ?desde ?n) (pintar ?n rojo) (ir ?n ?hasta))))
)
"""


def test_demand_binds_what_only_the_caller_knows(monkeypatch: pytest.MonkeyPatch) -> None:
    from pyplanner.grounding import htn
    from pyplanner.grounding.grounder import relaxed_instances as original

    composed: list[tuple[str, tuple[str, ...]]] = []

    def spy(*args: Any) -> set[tuple[str, tuple[str, ...]]]:
        result = original(*args)
        composed.extend(result)
        return result

    monkeypatch.setattr(htn, "relaxed_instances", spy)
    sites = " ".join(f"S{i}" for i in range(8))
    links = " ".join(f"(enlace S{i} S{j})" for i in range(8) for j in range(8) if i != j)
    problem = f"""
    (define (problem Vuelta) (:domain Camino)
      (:objects {sites} - sitio)
      (:init (en S0) {links})
      (:tasks-goal :tasks ((ir S0 S7))))
    """
    grounding = ground_htn(*load(CAMINO, problem))
    # Ya en la composición relajada: el destino solo llega desde la red objetivo (de abajo
    # arriba saldrían los 64 pares), y pintar solo se pide con rojo, aunque su precondición no
    # diga nada del color.
    paths = [args for name, args in composed if name.startswith("ir@paso")]
    assert paths and {args[1] for args in paths} == {"s7"}
    colors = {args[1] for name, args in composed if name.startswith("pintar")}
    assert colors == {"rojo"}
    assert {key[1][1] for key in grounding.methods if key[0] == "ir"} == {"s7"}


BASES = """
(define (domain Bases)
  (:requirements :typing :htn-expansion :negative-preconditions)
  (:types sitio)
  (:predicates (en ?s - sitio) (es-base ?s - sitio))
  (:action volar :parameters (?a ?b - sitio) :precondition (en ?a)
    :effect (and (not (en ?a)) (en ?b)))
  (:task Visitar :parameters (?l - sitio)
    (:method desde-la-base :precondition (and (es-base ?b) (en ?b))
      :tasks ((volar ?b ?l) (volar ?l ?b)))))
"""


def test_a_static_predicate_of_one_argument_binds_the_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (es-base ?b) no tiene nada ligado, pero sus valores son pocos (nunca más que los sitios):
    # liga ?b, y volar solo se pide entre la base y cada punto. Antes se instanciaba de abajo
    # arriba con todos los pares (en series-drones, cientos de miles de instancias).
    from pyplanner.grounding import htn
    from pyplanner.grounding.grounder import relaxed_instances as original

    composed: list[tuple[str, tuple[str, ...]]] = []

    def spy(*args: Any) -> set[tuple[str, tuple[str, ...]]]:
        result = original(*args)
        composed.extend(result)
        return result

    monkeypatch.setattr(htn, "relaxed_instances", spy)
    sites = " ".join(f"S{i}" for i in range(8))
    problem = f"""
    (define (problem Ronda) (:domain Bases)
      (:objects {sites} - sitio)
      (:init (en S0) (es-base S0))
      (:tasks-goal :tasks ((Visitar S3) (Visitar S5))))
    """
    grounding = ground_htn(*load(BASES, problem))
    flights = {args for name, args in composed if name.startswith("volar")}
    assert flights and all("s0" in args for args in flights)
    assert {a.args for a in grounding.task.actions if a.name == "volar"} == {
        ("s0", "s3"),
        ("s3", "s0"),
        ("s0", "s5"),
        ("s5", "s0"),
    }


def test_inline_effects_reach_the_tasks_after_them() -> None:
    """Lo que añade una inline puede hacer falta en una tarea que va detrás: la relajación
    tiene que dejar aplicar la inline antes de realizar esa tarea."""
    text = """
    (define (domain Señales)
      (:requirements :typing :htn-expansion)
      (:types sitio)
      (:predicates (abierto ?s - sitio) (marcado ?s - sitio))
      (:action cerrar :parameters (?s - sitio) :precondition (marcado ?s) :effect ())
      (:task Revisar :parameters (?s - sitio)
        (:method uno :precondition ()
          :tasks ((:inline (abierto ?s) (marcado ?s)) (cerrar ?s)))))
    """
    problem = """
    (define (problem Hoy) (:domain Señales) (:objects S1 S2 - sitio) (:init (abierto S1))
      (:tasks-goal :tasks ((Revisar S1))))
    """
    grounding = ground_htn(*load(text, problem))
    assert [i.binding for i in grounding.instances.values() if i.task[0] == "revisar"] == [
        (("?s", "s1"),)
    ]
