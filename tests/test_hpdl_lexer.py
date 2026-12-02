"""Léxico de HPDL: tokens nuevos, mayúsculas, cadenas, código y s-expresiones."""

import pytest

from pyplanner.errors import PDDLSyntaxError
from pyplanner.hpdl.lexer import TokenKind, fold, tokenize
from pyplanner.hpdl.sexpr import Bracket, Code, Name, Text, parse_sexprs
from pyplanner.pddl.sexpr import SList


def kinds_and_texts(text: str) -> list[tuple[TokenKind, str]]:
    return [(t.kind, t.text) for t in tokenize(text)]


def test_brackets_are_tokens() -> None:
    assert kinds_and_texts("[(a)(b)]") == [
        (TokenKind.LBRACKET, "["),
        (TokenKind.LPAREN, "("),
        (TokenKind.SYMBOL, "a"),
        (TokenKind.RPAREN, ")"),
        (TokenKind.LPAREN, "("),
        (TokenKind.SYMBOL, "b"),
        (TokenKind.RPAREN, ")"),
        (TokenKind.RBRACKET, "]"),
    ]


def test_angles_and_cuts_are_symbols() -> None:
    assert [t.text for t in tokenize("< (a) !(b) > :!inline")] == [
        "<",
        "(",
        "a",
        ")",
        "!",
        "(",
        "b",
        ")",
        ">",
        ":!inline",
    ]


def test_only_ascii_letters_are_folded() -> None:
    (token,) = tokenize("PEÑA")
    assert token.text == "peÑa"
    assert token.spelling == "PEÑA"
    assert fold("Léxico") == "léxico" and fold("LÉXICO") == "lÉxico"


def test_strings_keep_their_case_and_may_span_lines() -> None:
    tokens = list(tokenize('(:tag prettyprint "Mover ?x\n a las ?end") b', "d.hpdl"))
    string = tokens[3]
    assert string.kind is TokenKind.STRING
    assert string.text == "Mover ?x\n a las ?end"
    assert (tokens[-1].text, tokens[-1].location.line, tokens[-1].location.column) == ("b", 2, 15)


def test_code_runs_to_the_matching_brace() -> None:
    text = '(f ?x) {\n  d = {"}": 1}  # } en un comentario\n  return d["}"] + ?x\n} (g)'
    tokens = list(tokenize(text))
    code = [t for t in tokens if t.kind is TokenKind.CODE]
    assert len(code) == 1
    assert code[0].text.strip().startswith('d = {"}": 1}')
    assert code[0].text.strip().endswith('return d["}"] + ?x')
    assert tokens[-3].text == "(" and tokens[-2].text == "g"


@pytest.mark.parametrize(
    ("text", "message"),
    [('"abierta', "cadena sin cerrar"), ("{ return 1", "sin cerrar"), ("a }", "sin abrir")],
)
def test_unclosed_strings_and_code(text: str, message: str) -> None:
    with pytest.raises(PDDLSyntaxError, match=message):
        list(tokenize(text))


def test_sexprs_distinguish_lists_brackets_and_atoms() -> None:
    (expr,) = parse_sexprs('(m [(a) (b)] "texto" { return 1 } Nombre)')
    assert type(expr) is SList
    _m, block, text, code, name = expr.items
    assert isinstance(block, Bracket) and len(block.items) == 2
    assert isinstance(text, Text) and text.value == "texto"
    assert isinstance(code, Code) and code.value.strip() == "return 1"
    assert isinstance(name, Name) and (name.value, name.spelling) == ("nombre", "Nombre")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("(a]", "se esperaba '\\)'"),
        ("[a)", "se esperaba '\\]'"),
        ("(a", "sin cerrar"),
        ("a]", "sin abrir"),
    ],
)
def test_unbalanced_delimiters(text: str, message: str) -> None:
    with pytest.raises(PDDLSyntaxError, match=message):
        parse_sexprs(text)
