"""Análisis léxico de HPDL (HTN-PDDL), el lenguaje del planificador SIADEX.

HPDL añade a PDDL cuatro clases de token:

* ``[`` y ``]``, que delimitan los bloques sin orden de una red de tareas;
* las cadenas entre comillas dobles (los textos de ``:meta`` y las fechas);
* el código Python entre llaves (``{ return ?x * 2 }``), que se toma como texto hasta la llave
  que cierra. Se cuenta el anidamiento de las llaves fuera de las cadenas y los comentarios
  de Python.

``<`` y ``>`` son símbolos: dentro de una expresión son comparaciones y, sueltos en una red de
tareas, abren y cierran un bloque de permutaciones. Eso lo decide el parser.

**Mayúsculas.** Como SIADEX, HPDL no distingue mayúsculas en ASCII, pero sí en las demás letras
(``PEÑA`` y ``Peña`` son nombres distintos). Cada símbolo guarda dos textos: ``text``, con las
letras ASCII en minúsculas, que es el que identifica el nombre, y ``spelling``, tal como está
escrito, para escribir los planes con la grafía declarada.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto

from pyplanner.errors import PDDLSyntaxError, SourceLocation


class TokenKind(Enum):
    """Clase de un token de HPDL."""

    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    SYMBOL = auto()
    STRING = auto()
    CODE = auto()


@dataclass(frozen=True)
class Token:
    """Un token: su texto para identificarlo, su grafía original y su posición.

    En las cadenas y el código, ``text`` y ``spelling`` son el contenido sin delimitadores y
    sin cambiar las mayúsculas.
    """

    kind: TokenKind
    text: str
    spelling: str
    location: SourceLocation


#: Solo las letras ASCII pasan a minúsculas.
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_DELIMITERS = frozenset('()[]{};"')
_SINGLE = {
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "[": TokenKind.LBRACKET,
    "]": TokenKind.RBRACKET,
}


def fold(text: str) -> str:
    """El texto con las letras ASCII en minúsculas (las demás no cambian)."""
    return text.translate(_ASCII_LOWER)


def tokenize(text: str, filename: str | None = None) -> Iterator[Token]:
    """Divide un texto HPDL en tokens.

    Raises:
        PDDLSyntaxError: si una cadena o un bloque de código no se cierran.
    """
    line = 1
    line_start = 0
    i = 0
    n = len(text)

    def location(at: int) -> SourceLocation:
        return SourceLocation(line, at - line_start + 1, filename)

    while i < n:
        char = text[i]
        if char == "\n":
            line += 1
            i += 1
            line_start = i
        elif char.isspace():
            i += 1
        elif char == ";":
            while i < n and text[i] != "\n":
                i += 1
        elif char in _SINGLE:
            yield Token(_SINGLE[char], char, char, location(i))
            i += 1
        elif char == '"':
            opened = location(i)
            end = text.find('"', i + 1)
            if end < 0:
                raise PDDLSyntaxError("cadena sin cerrar", opened)
            content = text[i + 1 : end]
            yield Token(TokenKind.STRING, content, content, opened)
            line += content.count("\n")
            if "\n" in content:
                line_start = i + 1 + content.rindex("\n") + 1
            i = end + 1
        elif char == "{":
            opened = location(i)
            end = _code_end(text, i + 1)
            if end < 0:
                raise PDDLSyntaxError("bloque de código { … } sin cerrar", opened)
            content = text[i + 1 : end]
            yield Token(TokenKind.CODE, content, content, opened)
            line += content.count("\n")
            if "\n" in content:
                line_start = i + 1 + content.rindex("\n") + 1
            i = end + 1
        elif char == "}":
            raise PDDLSyntaxError("llave de cierre sin abrir", location(i))
        else:
            start = i
            while i < n and not text[i].isspace() and text[i] not in _DELIMITERS:
                i += 1
            spelling = text[start:i]
            yield Token(TokenKind.SYMBOL, fold(spelling), spelling, location(start))


def _code_end(text: str, i: int) -> int:
    """Posición de la llave que cierra un bloque de código que empieza en ``i``, o -1.

    Las llaves dentro de cadenas de Python (con comillas simples, dobles o triples) y de
    comentarios (``#`` hasta el final de la línea) no cuentan.
    """
    depth = 1
    n = len(text)
    while i < n:
        char = text[i]
        if char == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if char in "'\"":
            quote = text[i : i + 3] if text[i : i + 3] in ("'''", '"""') else char
            j = i + len(quote)
            while j < n and text[j : j + len(quote)] != quote:
                j += 2 if text[j] == "\\" else 1
            i = j + len(quote)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1
