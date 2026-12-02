"""Esquema JSON v8: los documentos HPDL lo cumplen y lo de HPDL no entra en un documento PDDL."""

import copy
from typing import Any

import pytest

from pyplanner.errors import SchemaValidationError, UnsupportedFeatureError
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain
from pyplanner.pddl import parse_pddl
from pyplanner.schema import SCHEMA_VERSION, validate_document
from tests.test_hpdl_parser import DOMAIN, PROBLEM

PDDL_DOMAIN = """
(define (domain d) (:requirements :strips :typing)
  (:types bloque)
  (:predicates (libre ?b - bloque))
  (:action coger :parameters (?b - bloque) :precondition (libre ?b) :effect (not (libre ?b))))
"""


@pytest.mark.parametrize("text", [DOMAIN, PROBLEM])
@pytest.mark.parametrize("locations", [True, False])
def test_hpdl_documents_follow_the_schema(text: str, locations: bool) -> None:
    document = parse_hpdl(text, "f.hpdl", locations=locations)
    assert document["version"] == SCHEMA_VERSION == 8
    validate_document(document)


def pddl_with(change: Any) -> dict[str, Any]:
    document = parse_pddl(PDDL_DOMAIN, locations=False)
    change(document)
    return document


def set_precondition(op: dict[str, Any]) -> Any:
    def change(document: dict[str, Any]) -> None:
        document["actions"][0]["precondition"] = op

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(tasks=[]), "la sección 'tasks'"),
        (lambda d: d.update(spelling={"a": "A"}), "la sección 'spelling'"),
        (set_precondition({"op": "cut", "arg": {"op": "and", "args": []}}), "'cut'"),
        (set_precondition({"op": "!=", "args": ["?b", "?b"]}), "'!='"),
        (
            set_precondition(
                {"op": "atom", "predicate": "libre", "args": [{"variable": "?b", "type": "bloque"}]}
            ),
            "variable con tipo",
        ),
        (lambda d: d["actions"][0].update(meta=[{"name": "n", "text": "t"}]), "'meta'"),
    ],
)
def test_hpdl_constructs_are_rejected_in_pddl(change: Any, message: str) -> None:
    document = pddl_with(change)
    with pytest.raises(SchemaValidationError, match=message):
        validate_document(document)
    hpdl = copy.deepcopy(document)
    hpdl["language"] = "hpdl"
    validate_document(hpdl)  # en un documento HPDL sí pueden ir


def test_each_language_needs_its_goal() -> None:
    hpdl = parse_hpdl(PROBLEM, locations=False)
    del hpdl["tasks_goal"]
    with pytest.raises(SchemaValidationError, match="tasks_goal"):
        validate_document(hpdl)
    pddl = parse_pddl(
        "(define (problem p) (:domain d) (:objects a - bloque) (:init) (:goal (libre a)))",
        locations=False,
    )
    del pddl["goal"]
    with pytest.raises(SchemaValidationError, match="goal"):
        validate_document(pddl)


def test_loader_rejects_what_is_not_supported_yet() -> None:
    # El ejemplo usa :customization (el tiempo de HPDL, v1.4): cumple el esquema, pero la
    # fase 2 todavía no lo carga.
    with pytest.raises(UnsupportedFeatureError, match=":customization"):
        load_domain(parse_hpdl(DOMAIN))


def test_times_cannot_be_negative() -> None:
    document = parse_hpdl(PROBLEM, locations=False)
    window = next(e for e in document["init"] if e["op"] == "between")
    window["from"] = -5
    with pytest.raises(SchemaValidationError):
        validate_document(document)
