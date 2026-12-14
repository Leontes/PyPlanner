"""Esquema JSON del formato de entrada del planificador y su validación estructural.

El esquema (``pddl.schema.json``) es el contrato entre la fase 1 del parser (PDDL → JSON) y
la fase 2 (JSON → objetos internos). También es el formato que usará cualquier otro
componente que quiera pasarle una tarea al planificador sin escribir PDDL.
"""

import json
from functools import cache
from importlib.resources import files
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError, best_match

from pyplanner.errors import SchemaValidationError

#: Versión más reciente del formato JSON que genera y acepta el planificador.
SCHEMA_VERSION = 11

#: Lo que solo puede aparecer en un documento HPDL (``"language": "hpdl"``): secciones del
#: documento, operadores y claves de cualquier nodo.
_HPDL_SECTIONS = ("tasks", "customization", "pyinit", "spelling", "tasks_goal", "tasks_goal_meta")
_HPDL_OPS = frozenset(
    {
        "cut",
        "sortby",
        "bind",
        "print",
        "!=",
        "maintain",
        "release",
        "variable",
        "abs",
        "sqrt",
        "pow",
        "between",
        "at-time",
    }
)
_HPDL_KEYS = ("meta", "code", "implicit", "date")


@cache
def load_schema() -> dict[str, Any]:
    """Devuelve el esquema JSON como diccionario."""
    text = files(__package__).joinpath("pddl.schema.json").read_text(encoding="utf-8")
    schema: dict[str, Any] = json.loads(text)
    return schema


@cache
def _validator() -> Draft202012Validator:
    schema = load_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_document(document: Any) -> None:
    """Comprueba que un documento cumple el esquema y, si no es HPDL, que no usa nada de HPDL.

    Raises:
        SchemaValidationError: con el error más relevante y su ruta dentro del documento.
    """
    error = best_match(_validator().iter_errors(document))
    if error is not None:
        raise SchemaValidationError(
            f"el documento no cumple el esquema: {error.message}", path=_format_path(error)
        )
    if isinstance(document, dict) and document.get("language") != "hpdl":
        found = _hpdl_construct(document)
        if found is not None:
            what, path = found
            raise SchemaValidationError(
                f"{what} solo puede aparecer en un documento HPDL ('language': 'hpdl')",
                path=path or "<raíz>",
            )


def _hpdl_construct(document: dict[str, Any]) -> tuple[str, str] | None:
    """La primera construcción exclusiva de HPDL de un documento, con su ruta, o ``None``."""
    for section in _HPDL_SECTIONS:
        if section in document:
            return f"la sección '{section}'", section
    for node, path in _walk(document, ""):
        if node.get("op") in _HPDL_OPS:
            return f"el operador '{node['op']}'", path
        if node.get("comparator") == "!=":
            return "el comparador '!='", path
        if "variable" in node and "op" not in node:
            return "una variable con tipo dentro de un literal", path
        if isinstance(node.get("parent"), list):
            return "la herencia múltiple de tipos", path
        if node.get("op") == "fluent" and any(not isinstance(a, str | dict) for a in node["args"]):
            return "un número como argumento de una función", path
        for key in _HPDL_KEYS:
            if key in node:
                return f"la clave '{key}'", path
    return None


def _walk(node: Any, path: str) -> Any:
    """Los objetos JSON de un documento, con su ruta (``actions[0].effect``)."""
    if isinstance(node, dict):
        yield node, path
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _walk(value, f"{path}[{i}]")


def _format_path(error: ValidationError) -> str:
    """Convierte la ruta de un error de ``jsonschema`` en algo como ``actions[0].effect``."""
    path = ""
    for part in error.absolute_path:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return path.lstrip(".") or "<raíz>"
