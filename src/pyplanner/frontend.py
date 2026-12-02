"""Lectura de tareas desde fichero, en PDDL, HPDL o JSON.

Un fichero ``.json`` se considera ya convertido y va directo a la fase 2. Uno ``.hpdl`` pasa
por la fase 1 de HPDL (:mod:`pyplanner.hpdl.parser`), y cualquier otro se trata como PDDL; los
dos pasan después por la fase 2. Así la CLI y los tests usan el mismo camino que usará el
planificador integrado en otro sistema.
"""

import json
from pathlib import Path
from typing import Any

from pyplanner.errors import SchemaValidationError
from pyplanner.hpdl.parser import parse_hpdl_file
from pyplanner.loader import load_domain, load_problem
from pyplanner.loader.ast import Domain, Problem
from pyplanner.pddl import parse_file


def read_document(path: str | Path, *, locations: bool = True) -> dict[str, Any]:
    """Devuelve el documento JSON de un fichero ``.json``, ``.hpdl`` o ``.pddl``.

    Raises:
        PDDLError: si el fichero PDDL no es válido o el JSON no se puede leer.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"{path}: JSON mal formado: {exc}") from exc
        if isinstance(document, dict):
            document.setdefault("source", str(path))
        return document  # type: ignore[no-any-return]
    if path.suffix.lower() == ".hpdl":
        return parse_hpdl_file(path, locations=locations)
    return parse_file(path, locations=locations)


def read_domain(path: str | Path) -> Domain:
    """Lee un dominio en PDDL, HPDL o JSON y lo convierte en AST."""
    return load_domain(read_document(path))


def read_problem(path: str | Path, domain: Domain) -> Problem:
    """Lee un problema en PDDL, HPDL o JSON y lo convierte en AST, comprobándolo contra
    ``domain``."""
    return load_problem(read_document(path), domain)
