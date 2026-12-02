"""Árbol de s-expresiones de HPDL.

Reutiliza :class:`~pyplanner.pddl.sexpr.Symbol` y :class:`~pyplanner.pddl.sexpr.SList` de
PDDL, para que el parser de HPDL pueda aprovechar el de PDDL, y añade:

* :class:`Name`: un símbolo con su grafía original (``value`` es la identificadora, con las
  letras ASCII en minúsculas);
* :class:`Bracket`: una lista entre corchetes (un bloque sin orden de una red de tareas);
* :class:`Text` y :class:`Code`: una cadena y un bloque de código Python. Son símbolos para que
  el árbol tenga un solo tipo de átomo, pero el parser no los acepta como nombres.
"""

from dataclasses import dataclass

from pyplanner.errors import PDDLSyntaxError, SourceLocation
from pyplanner.hpdl.lexer import TokenKind, tokenize
from pyplanner.pddl.sexpr import SExpr, SList, Symbol


@dataclass(frozen=True)
class Name(Symbol):
    """Un símbolo de HPDL con su grafía original."""

    spelling: str = ""


@dataclass(frozen=True)
class Text(Symbol):
    """Una cadena entre comillas (``value`` es su contenido, sin cambiar las mayúsculas)."""


@dataclass(frozen=True)
class Code(Symbol):
    """Un bloque de código Python entre llaves (``value`` es su contenido)."""


@dataclass(frozen=True)
class Bracket(SList):
    """Una lista entre corchetes: un bloque sin orden de una red de tareas."""


_CLOSE = {TokenKind.LPAREN: TokenKind.RPAREN, TokenKind.LBRACKET: TokenKind.RBRACKET}
_CLOSE_TEXT = {TokenKind.RPAREN: ")", TokenKind.RBRACKET: "]"}


def parse_sexprs(text: str, filename: str | None = None) -> list[SExpr]:
    """Convierte un texto HPDL en la lista de s-expresiones de nivel superior.

    Raises:
        PDDLSyntaxError: si los paréntesis o los corchetes no están equilibrados.
    """
    stack: list[tuple[TokenKind, SourceLocation, list[SExpr]]] = []
    top: list[SExpr] = []
    for token in tokenize(text, filename):
        if token.kind in _CLOSE:
            stack.append((token.kind, token.location, []))
        elif token.kind in _CLOSE_TEXT:
            if not stack:
                raise PDDLSyntaxError(f"'{_CLOSE_TEXT[token.kind]}' sin abrir", token.location)
            opener, location, items = stack.pop()
            if _CLOSE[opener] is not token.kind:
                expected = _CLOSE_TEXT[_CLOSE[opener]]
                raise PDDLSyntaxError(
                    f"se esperaba '{expected}' para cerrar lo abierto en {location}",
                    token.location,
                )
            kind = Bracket if opener is TokenKind.LBRACKET else SList
            node = kind(tuple(items), location)
            (stack[-1][2] if stack else top).append(node)
        else:
            atom: Symbol
            if token.kind is TokenKind.STRING:
                atom = Text(token.text, token.location)
            elif token.kind is TokenKind.CODE:
                atom = Code(token.text, token.location)
            else:
                atom = Name(token.text, token.location, token.spelling)
            (stack[-1][2] if stack else top).append(atom)
    if stack:
        _, location, _ = stack[-1]
        raise PDDLSyntaxError("paréntesis o corchete sin cerrar", location)
    return top
