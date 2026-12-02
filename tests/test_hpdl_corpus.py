"""El lector de HPDL sobre HPDL real: las colecciones jerárquicas del catálogo traducidas.

El catálogo (``vendor/PDDLDomains``) traduce sus colecciones HTN de HDDL a HPDL y tiene su propio
lector de HPDL. Aquí se traduce el problema más pequeño de cada colección (``htn-smoke-test``),
se lee con la fase 1 de PyPlanner y se compara la estructura con la que ve el lector del
catálogo: las mismas tareas, métodos, acciones y predicados, la misma forma de cada red, y en
cada problema los mismos objetos, el mismo estado inicial y la misma red objetivo.

Después cada problema pasa por la fase 2. Los que todavía no cargan se esperan con su error
(:data:`KNOWN`), para que el test avise cuando dejen de fallar.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from pyplanner.errors import PDDLError, UndeclaredRequirementError, UnsupportedFeatureError
from pyplanner.hpdl.parser import parse_hpdl
from pyplanner.loader import load_domain, load_problem
from tests.catalog import catalog, htn_instances

#: Lo que todavía no carga en la fase 2, por colección: el error y un trozo de su mensaje.
#:
#: * La traducción del catálogo (``v1.3-hpdl``) escribe ``(not (and ...))`` en los efectos
#:   condicionales sin declarar ``:disjunctive-preconditions``, que el modo estricto exige. Es
#:   un fallo del traductor; cuando se corrija en el catálogo, estas colecciones cargarán.
#: * um-translog usa herencia múltiple de tipos, que PyPlanner todavía no admite.
#: * HDDL 2.1 tiene acciones durativas, y el tiempo de HPDL todavía no se admite.
KNOWN: dict[str, tuple[type[PDDLError], str]] = {
    **{
        collection: (UndeclaredRequirementError, ":disjunctive-preconditions")
        for collection in (
            "ipc-2020-htn-partial-order/monroe-fully-observable",
            "ipc-2020-htn-partial-order/monroe-partially-observable",
            "ipc-2020-htn-total-order/hiking",
            "ipc-2020-htn-total-order/monroe-fully-observable",
            "ipc-2020-htn-total-order/monroe-partially-observable",
            "ipc-2020-htn-total-order/snake",
            "ipc-2020-htn-total-order/towers",
            "ipc-2023-htn-total-order/snake",
        )
    },
    "ipc-2020-htn-partial-order/um-translog": (UnsupportedFeatureError, "herencia múltiple"),
    "hddl-2.1/satellite": (UnsupportedFeatureError, "acción durativa"),
    "hddl-2.1/transport": (UnsupportedFeatureError, "acción durativa"),
}


@pytest.fixture(scope="module")
def translated() -> list[tuple[str, str, str]]:
    """Los ficheros HPDL traducidos: (colección, nombre del fichero, texto)."""
    catalog()  # importa pddldomains del submódulo
    from pddldomains.hpdl import translate_files

    by_collection: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for instance in htn_instances():
        by_collection[instance.collection].append(
            (
                instance.problem.stem,
                instance.domain.name,
                instance.domain.read_text(encoding="utf-8"),
                instance.problem.read_text(encoding="utf-8"),
            )
        )
    files: list[tuple[str, str, str]] = []
    for collection, problems in sorted(by_collection.items()):
        translation = translate_files(problems, collection=collection)
        files.extend((collection, name, text) for name, text in sorted(translation.files.items()))
    return files


def shape(node: dict[str, Any]) -> str:
    if node["kind"] in ("task", "inline", "achieve"):
        return "T"
    kind = {"sequence": "S", "parallel": "P", "permutation": "X"}[node["kind"]]
    return kind + "(" + "".join(shape(child) for child in node["children"]) + ")"


def reference_shape(node: Any) -> str:
    if node.kind in ("task", "inline", "achieve"):
        return "T"
    kind = {"sequence": "S", "parallel": "P", "permutation": "X"}[node.kind]
    return kind + "(" + "".join(reference_shape(child) for child in node.children) + ")"


def test_every_collection_is_translated(translated: list[tuple[str, str, str]]) -> None:
    collections = {collection for collection, _, _ in translated}
    assert len(collections) == len({i.collection for i in htn_instances()}) == 40
    assert sum(1 for _, name, _ in translated if name.startswith("domain")) >= 40


def test_same_structure_as_the_catalog_reader(translated: list[tuple[str, str, str]]) -> None:
    from pddldomains.hpdl import read_hpdl_domain, read_hpdl_problem

    for collection, name, text in translated:
        where = f"{collection}/{name}"
        document = parse_hpdl(text, where, locations=False)
        if document["kind"] == "domain":
            reference = read_hpdl_domain(text)
            mine = [shape(m["network"]) for t in document["tasks"] for m in t["methods"]]
            theirs = [reference_shape(m.network) for t in reference.tasks for m in t.methods]
            assert mine == theirs, where
            actions = len(document["actions"]) + len(document["durative_actions"])
            assert actions == len(reference.actions), where
            assert len(document["predicates"]) == len(reference.predicates), where
        else:
            reference_problem = read_hpdl_problem(text)
            assert len(document["objects"]) == len(reference_problem.objects), where
            assert len(document["init"]) == len(reference_problem.init), where
            assert reference_problem.tasks_goal is not None
            assert shape(document["tasks_goal"]) == reference_shape(reference_problem.tasks_goal), (
                where
            )


def test_names_keep_the_hddl_spelling(translated: list[tuple[str, str, str]]) -> None:
    # Los dominios de las IPC tienen nombres con mayúsculas (ultralight-cockpit, entre otros):
    # su grafía tiene que llegar al documento para escribir los planes como en el HDDL.
    spelled = [
        parse_hpdl(text, locations=False).get("spelling", {})
        for _, name, text in translated
        if name.startswith("domain")
    ]
    assert any(spelling for spelling in spelled)
    for spelling in spelled:
        assert all(key == value.lower() for key, value in spelling.items())


def test_files_are_utf8(translated: list[tuple[str, str, str]], tmp_path: Path) -> None:
    from pyplanner.hpdl.parser import parse_hpdl_file

    collection, name, text = translated[0]
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert parse_hpdl_file(path)["kind"] in ("domain", "problem"), collection


def test_documents_follow_the_schema(translated: list[tuple[str, str, str]]) -> None:
    from pyplanner.schema import validate_document

    for collection, name, text in translated:
        validate_document(parse_hpdl(text, f"{collection}/{name}"))


def load_pair(domain_text: str, problem_text: str, where: str) -> tuple[Any, Any]:
    """Carga un dominio y un problema HPDL por la fase 2."""
    domain = load_domain(parse_hpdl(domain_text, where))
    return domain, load_problem(parse_hpdl(problem_text, where), domain)


def test_phase_two(translated: list[tuple[str, str, str]]) -> None:
    files = {(collection, name): text for collection, name, text in translated}
    loaded = 0
    for collection, name, text in translated:
        if name.startswith("domain"):
            continue
        stem = name.removesuffix(".hpdl")
        domain_name = f"domain-{stem}.hpdl"
        if (collection, domain_name) not in files:
            domain_name = "domain.hpdl"
        where = f"{collection}/{name}"
        domain_text = files[(collection, domain_name)]
        if collection in KNOWN:
            error, message = KNOWN[collection]
            with pytest.raises(error, match=message):
                load_pair(domain_text, text, where)
            continue
        domain, problem = load_pair(domain_text, text, where)
        assert domain.language == problem.language == "hpdl", where
        assert domain.tasks and problem.tasks_goal is not None, where
        loaded += 1
    assert loaded == 40 - len(KNOWN)
