"""El código Python de HPDL: ``:PyInit``, las funciones y los derivados con código, y el módulo
``siadex``.

Es código arbitrario del dominio, así que solo se ejecuta si se pide: la opción ``--python`` de
``solve`` o ``python=True`` en la API. Sin ella, una tarea con código da un error que lo dice.
Leer un fichero (``parse``, ``check``) nunca lo ejecuta.

**Como en SIADEX:**

* el cuerpo de una función, ``(doble ?n) { return ?n * 2 }``, se envuelve en ``def doble(n):``, y
  se quitan los ``?`` de las variables fuera de las cadenas (``"?n"`` se queda como está). Un
  guion en el nombre de un parámetro pasa a ``_``, y una palabra reservada de Python lleva ``_``
  detrás;
* los objetos llegan como cadenas, con su nombre declarado, y los números como ``float``;
* ``:PyInit`` se ejecuta una vez, antes que nada (el del dominio y después el del problema), y
  comparte los nombres globales con las funciones;
* un derivado, ``(:derived (vecino ?x ?y) { … })``, recibe así los argumentos ligados, y en lugar
  de cada variable libre, una lista vacía que el código rellena con sus valores. Con varias
  libres, valen todas las combinaciones, en el orden de SIADEX: se van añadiendo las variables
  en el orden de los parámetros, y el último valor de cada una extiende las combinaciones que
  ya hay, que los demás copian al final (con ``?y = [b, c]`` y ``?z = [d, e]``: b e, c e, b d,
  c d). Lo que devuelve no cuenta (ver :meth:`PythonCode.call_derived`).

**Diferencias:** es Python 3 (SIADEX usa Python 2.7, y lo escrito para él puede necesitar
retoques). Una excepción, o un valor que no es un número ni un booleano, para con un error que
dice qué función y con qué argumentos (SIADEX avisa y da 0). Un derivado con todos los
argumentos ligados es cierto si lo que devuelve lo es (en SIADEX es siempre falso).

**Funciones puras.** Se supone que el resultado solo depende de los argumentos: se calcula una
vez por argumentos, al instanciar, como el valor de una función fija. Si una acción la asigna, su
código da el valor inicial, y desde entonces vale lo asignado (como en SIADEX). Un argumento que
es una variable numérica de ``bind`` (:class:`~pyplanner.loader.ast.CodeCall`) con un valor que
cambia hace que se calcule en la búsqueda, como el código que lee el estado. Los derivados con
código pasan a ser hechos fijos (ver :mod:`pyplanner.grounding.htn_python`).

**El módulo** ``siadex`` (``import siadex``):

* ``get_lunifiers(("p", "a", None))``: las ligaduras de un patrón en el estado actual, una lista
  por hecho cierto que encaja, con los valores de los ``None`` (los objetos, con su nombre
  declarado). Sin ``None``, ``[[]]`` si el hecho es cierto y ``[]`` si no. En SIADEX las imprime
  y devuelve una tupla vacía. Una función o un derivado cuyo código lo nombra lee el estado:
  no es pura, y se evalúa en la búsqueda, con el control (ver
  :mod:`pyplanner.grounding.htn_control`), en las precondiciones de las acciones y los métodos
  y en las condiciones de las inlines; al instanciar, y para la heurística, cuenta como que se
  puede cumplir. En otro sitio, todavía no se admite;
* ``ver()``: la versión de PyPlanner;
* ``add_literal``, que en SIADEX añade un hecho al estado desde una condición, todavía no se
  admite: llamarlo da un error.
"""

import keyword
import re
import sys
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from pyplanner.errors import PDDLError, UnsupportedFeatureError
from pyplanner.loader.ast import Domain, Problem
from pyplanner.names import fold

#: Un término de una función instanciado: su nombre y sus argumentos.
Key = tuple[str, tuple[str, ...]]

#: Los hechos ciertos de un predicado en un estado: sus argumentos, en su orden.
Facts = Callable[[str], Iterable[tuple[str, ...]]]

_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_READS_STATE = re.compile(r"\bget_lunifiers\b")


class PythonCodeError(PDDLError):
    """El código Python de un dominio no se puede ejecutar, o da algo que no es un número."""


class PythonNotAllowedError(UnsupportedFeatureError):
    """La tarea tiene código Python y no se ha pedido ejecutarlo."""


def has_code(domain: Domain, problem: Problem) -> bool:
    """Si la tarea tiene código Python."""
    return bool(domain.pyinit or problem.pyinit or _with_code(domain))


def _with_code(domain: Domain) -> list[str]:
    """Los nombres de las funciones y los derivados con código."""
    names = [f.name for f in domain.functions if f.code is not None]
    names.extend(r.predicate for r in domain.derived if r.code is not None)
    return list(dict.fromkeys(names))


def require_permission(domain: Domain, problem: Problem, allowed: bool) -> None:
    """Da un error si la tarea tiene código Python y no se ha pedido ejecutarlo.

    Raises:
        PythonNotAllowedError: si no se puede ejecutar.
    """
    if allowed or not has_code(domain, problem):
        return
    names = _with_code(domain)
    what = f"código en {', '.join(names[:3])}{'…' if len(names) > 3 else ''}"
    raise PythonNotAllowedError(
        f"la tarea tiene código Python ({what if names else 'en :PyInit'}), que solo se ejecuta "
        "si se pide: con la opción --python de solve, o python=True en la API"
    )


@dataclass
class PythonCode(Mapping[Key, float]):
    """Las funciones con código de una tarea, como los valores de sus términos, y sus derivados
    con código (ver el módulo).

    Se compila la primera vez que hace falta un valor, y lo compilado no se copia a otros
    procesos: allí se vuelve a compilar (y a ejecutar ``:PyInit``).
    """

    #: Por función: los nombres de sus parámetros en Python y su cuerpo.
    functions: dict[str, tuple[tuple[str, ...], str]]
    #: ``:PyInit`` del dominio y del problema.
    pyinit: tuple[str, ...] = ()
    #: La grafía declarada de los nombres (los objetos llegan así al código).
    spelling: dict[str, str] = field(default_factory=dict)
    #: Por derivado con código: los nombres de sus parámetros en Python y su cuerpo.
    derived: dict[str, tuple[tuple[str, ...], str]] = field(default_factory=dict)
    #: Los tipos de los parámetros de cada derivado con código.
    derived_types: dict[str, tuple[tuple[str, ...], ...]] = field(default_factory=dict)
    _namespace: dict[str, Any] | None = field(default=None, repr=False)
    _values: dict[Key, float] = field(default_factory=dict, repr=False)

    @classmethod
    def of(cls, domain: Domain, problem: Problem) -> "PythonCode | None":
        """El código de la tarea, o ``None`` si no tiene."""
        if not has_code(domain, problem):
            return None
        functions = {
            f.name: (tuple(p.name for p in f.parameters), f.code)
            for f in domain.functions
            if f.code is not None
        }
        derived = {
            r.predicate: (tuple(p.name for p in r.parameters), r.code)
            for r in domain.derived
            if r.code is not None
        }
        derived_types = {
            r.predicate: tuple(p.types for p in r.parameters)
            for r in domain.derived
            if r.code is not None
        }
        pyinit = tuple(code for code in (domain.pyinit, problem.pyinit) if code)
        spelling = dict((*domain.spelling, *problem.spelling))
        return cls(functions, pyinit, spelling, derived, derived_types)

    @cached_property
    def impure(self) -> frozenset[str]:
        """Las funciones y los derivados que leen el estado (ver el módulo)."""
        bodies = {**self.functions, **self.derived}
        return frozenset(n for n, (_, code) in bodies.items() if _READS_STATE.search(code))

    # --- Como valores de una tarea ------------------------------------------------------------

    def __getitem__(self, key: Key) -> float:
        if key[0] not in self.functions:
            raise KeyError(key)
        if key[0] in self.impure:
            raise UnsupportedFeatureError(
                f"todavía no se admite la función '{key[0]}', que lee el estado "
                "(siadex.get_lunifiers), fuera de las precondiciones de las acciones y los "
                "métodos y de las condiciones de las inlines"
            )
        value = self._values.get(key)
        if value is None:
            value = self._values[key] = self.call(*key)
        return value

    def __iter__(self) -> Iterator[Key]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_namespace": None}

    # --- Ejecutar el código -------------------------------------------------------------------

    def call(self, function: str, args: tuple[str, ...], facts: Facts | None = None) -> float:
        """El valor de la función con esos argumentos (nombres de objetos o números escritos).
        ``facts``: los hechos del estado, para ``siadex.get_lunifiers``.

        Raises:
            PythonCodeError: si el código falla o no da un número.
        """
        namespace = self._compiled()
        values = tuple(
            float(arg) if _NUMBER.match(arg) else self.spelling.get(arg, arg) for arg in args
        )
        shown = f"({' '.join([function, *(str(v) for v in values)])})"
        try:
            with _State(self, facts):
                result = namespace[_identifier(function)](*values)
        except UnsupportedFeatureError:
            raise
        except (Exception, SystemExit) as error:
            raise PythonCodeError(
                f"el código de {shown} falla: {type(error).__name__}: {error}"
            ) from error
        if isinstance(result, bool | int | float):
            return float(result)
        raise PythonCodeError(
            f"{shown} devuelve {type(result).__name__}, y una función tiene que devolver un "
            "número o un booleano"
        )

    def call_derived(
        self, name: str, args: tuple[str | None, ...], facts: Facts | None = None
    ) -> list[tuple[object, ...]]:
        """Lo que da el derivado ``name`` con esos argumentos (``None``, los libres): una tupla
        por ligadura, con los argumentos ligados tal como llegan y los valores de las listas en
        el lugar de los libres, sin comprobar (ver el módulo). Con todo ligado, ``args`` si es
        cierto. ``facts``: los hechos del estado, para ``siadex.get_lunifiers``.

        Raises:
            PythonCodeError: si el código falla, o con todo ligado, no da un booleano o un
                número.
        """
        namespace = self._compiled()
        lists: list[list[object]] = []
        values: list[object] = []
        for arg in args:
            if arg is None:
                lists.append([])
                values.append(lists[-1])
            else:
                values.append(self.spelling.get(arg, arg))
        shown = f"({' '.join([name, *('?' if v is None else str(v) for v in args)])})"
        try:
            with _State(self, facts):
                result = namespace[_identifier(name)](*values)
        except UnsupportedFeatureError:
            raise
        except (Exception, SystemExit) as error:
            raise PythonCodeError(
                f"el código de {shown} falla: {type(error).__name__}: {error}"
            ) from error
        if not lists:
            if result is None or isinstance(result, bool | int | float):
                return [args] if result else []
            raise PythonCodeError(
                f"{shown} devuelve {type(result).__name__}, y un derivado con todos los "
                "argumentos ligados tiene que devolver un booleano o un número"
            )
        found = []
        for combination in _combinations(lists):
            free = iter(combination)
            found.append(tuple(next(free) if arg is None else arg for arg in args))
        return found

    def compile(self) -> None:
        """Compila las funciones y ejecuta ``:PyInit``, si no se ha hecho ya en este proceso.

        Raises:
            PythonCodeError: si algo falla.
        """
        self._compiled()

    def lunifiers(self, pattern: object, facts: Facts) -> list[list[object]]:
        """``siadex.get_lunifiers(pattern)`` con los hechos ``facts`` (ver el módulo)."""
        if not isinstance(pattern, tuple | list) or not pattern or not isinstance(pattern[0], str):
            raise TypeError(
                "get_lunifiers espera una tupla con el nombre del predicado y sus argumentos"
            )
        wanted: list[str | None] = []
        for arg in pattern[1:]:
            if arg is not None and not isinstance(arg, str | int | float):
                raise TypeError(f"get_lunifiers: {arg!r} no es un objeto, un número ni None")
            # Un número no encaja con nada: los argumentos de un predicado son objetos.
            wanted.append(fold(arg) if isinstance(arg, str) else None if arg is None else "")
        found: list[list[object]] = []
        for args in facts(fold(pattern[0])):
            if len(args) == len(wanted) and all(
                w is None or w == a for w, a in zip(wanted, args, strict=True)
            ):
                free = (a for w, a in zip(wanted, args, strict=True) if w is None)
                found.append([self.spelling.get(a, a) for a in free])
        return found

    def _compiled(self) -> dict[str, Any]:
        if self._namespace is not None:
            return self._namespace
        sys.modules["siadex"] = SIADEX  # para import siadex
        namespace: dict[str, Any] = {"__name__": "hpdl"}
        for i, code in enumerate(self.pyinit):
            _run(_body(code), namespace, f":PyInit{' del problema' if i else ''}")
        both = self.functions.keys() & self.derived.keys()
        if both:
            raise PythonCodeError(f"'{min(both)}' es a la vez una función y un derivado con código")
        bodies = [(name, body, f"la función '{name}'") for name, body in self.functions.items()]
        bodies += [(name, body, f"el derivado '{name}'") for name, body in self.derived.items()]
        for name, (parameters, code), where in bodies:
            arguments = [_identifier(p) for p in parameters]
            body = textwrap.indent(_body(_unmarked(code, parameters)), "    ")
            source = f"def {_identifier(name)}({', '.join(arguments)}):\n{body}\n"
            _run(source, namespace, where)
        self._namespace = namespace
        return namespace


class _State:
    """Durante una llamada al código, los hechos del estado para ``siadex.get_lunifiers``."""

    #: Los de las llamadas en curso (el código de una puede llamar a otra).
    active: list[tuple["PythonCode", Facts | None]] = []

    def __init__(self, code: PythonCode, facts: Facts | None) -> None:
        self.entry = (code, facts)

    def __enter__(self) -> None:
        _State.active.append(self.entry)

    def __exit__(self, *_: object) -> None:
        _State.active.pop()


def _get_lunifiers(pattern: object) -> list[list[object]]:
    code, facts = _State.active[-1] if _State.active else (None, None)
    if code is None or facts is None:
        raise RuntimeError(
            "siadex.get_lunifiers solo se puede usar en el código de una función o un derivado "
            "que lo nombre (se evalúan en la búsqueda, con el estado)"
        )
    return code.lunifiers(pattern, facts)


def _ver() -> str:
    from pyplanner import __version__

    return f"PyPlanner {__version__}"


def _add_literal(*_: object) -> int:
    raise UnsupportedFeatureError(
        "todavía no se admite siadex.add_literal: cambia el estado desde una condición"
    )


#: El módulo ``siadex`` del código (ver el módulo).
SIADEX = types.ModuleType("siadex", "La API de SIADEX para el código Python de HPDL.")
SIADEX.get_lunifiers = _get_lunifiers  # type: ignore[attr-defined]
SIADEX.ver = _ver  # type: ignore[attr-defined]
SIADEX.add_literal = _add_literal  # type: ignore[attr-defined]


def _combinations(lists: list[list[object]]) -> list[list[object]]:
    """Las combinaciones de los valores de las variables libres, en el orden de SIADEX (ver el
    módulo). Si alguna lista está vacía, ninguna."""
    rows: list[list[object]] = []
    for i, values in enumerate(lists):
        if not values:
            return []
        if i == 0:
            rows = [[value] for value in values]
            continue
        copies = [[*row, value] for value in values[:-1] for row in rows]
        rows = [[*row, values[-1]] for row in rows] + copies
    return rows


def _run(source: str, namespace: dict[str, Any], where: str) -> None:
    try:
        exec(compile(source, f"<{where}>", "exec"), namespace)  # noqa: S102 - ver el módulo
    except UnsupportedFeatureError:
        raise
    except (Exception, SystemExit) as error:
        message = f"el código de {where} falla: {type(error).__name__}: {error}"
        raise PythonCodeError(message) from error


def _identifier(name: str) -> str:
    """El nombre en Python de una función o una variable de HPDL."""
    name = name.lstrip("?").replace("-", "_")
    return f"{name}_" if keyword.iskeyword(name) else name


def _body(code: str) -> str:
    """El código sin las líneas vacías de los extremos ni la sangría común."""
    lines = [line.rstrip() for line in code.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[0] == lines[0].lstrip() and len(lines) > 1:
        return lines[0] + "\n" + textwrap.dedent("\n".join(lines[1:]))
    return textwrap.dedent("\n".join(lines)) or "pass"


def _unmarked(code: str, parameters: tuple[str, ...]) -> str:
    """El código con las variables sin ``?`` fuera de las cadenas y los comentarios: los
    parámetros, con su nombre en Python; las demás, sin más (como en SIADEX)."""
    names = sorted(parameters, key=len, reverse=True)
    out: list[str] = []
    i, quote = 0, ""
    while i < len(code):
        char = code[i]
        if quote:
            if char == "\\":
                out.append(code[i : i + 2])
                i += 2
                continue
            if code.startswith(quote, i):
                out.append(quote)
                i += len(quote)
                quote = ""
                continue
            out.append(char)
        elif char in "\"'":
            quote = char * 3 if code.startswith(char * 3, i) else char
            out.append(quote)
            i += len(quote)
            continue
        elif char == "#":
            end = code.find("\n", i)
            end = len(code) if end < 0 else end
            out.append(code[i:end])
            i = end
            continue
        elif char == "?":
            found = next((n for n in names if code.startswith(n, i)), None)
            if found is not None and not _continues(code, i + len(found)):
                out.append(_identifier(found))
                i += len(found)
                continue
            match = _NAME.match(code, i + 1)
            out.append(match.group(0) if match else "")
            i = match.end() if match else i + 1
            continue
        else:
            out.append(char)
        i += 1
    return "".join(out)


def _continues(code: str, i: int) -> bool:
    """Si en ``i`` sigue el nombre de una variable (para no tomar ``?a`` dentro de ``?ab``)."""
    return i < len(code) and (code[i].isalnum() or code[i] == "_")


__all__ = [
    "SIADEX",
    "Facts",
    "PythonCode",
    "PythonCodeError",
    "PythonNotAllowedError",
    "has_code",
    "require_permission",
]
