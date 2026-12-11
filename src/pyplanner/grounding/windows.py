"""Cuándo es cierto un hecho que solo cambia con el tiempo: las ventanas de HPDL.

Un hecho que ninguna acción cambia es cierto en una unión de intervalos cerrados: los de sus
ventanas (``(between a and b [and every n] p)``), los que dejan sus literales temporizados
(``(at t p)``, ``(at t (not p))``) y, si está en el estado inicial, desde el principio.

Exigir que un paso, o el tiempo entre dos, caiga en uno de esos intervalos no necesita elegir
ninguno. Los tiempos más tempranos de la red temporal son la menor solución de restricciones que
solo retrasan (``t_j ≥ t_i + w``), y esta es una más: si lo que hay no cabe en un intervalo, se
retrasa hasta el primero en que cabe. La menor solución sigue existiendo y se encuentra
propagando, así que no hay que probar los intervalos uno a uno ni se pierde ningún plan.

En el instante en que una ventana se abre o se cierra, el hecho vale como cierto y como falso,
pero en un orden: si un paso lo consulta cierto y otro que va detrás, falso, el segundo espera a que
se cierre (:meth:`Windows.until`). También eso solo retrasa.

Las ventanas periódicas no se despliegan: cada consulta calcula las repeticiones que necesita, así
que no hace falta un horizonte.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import lru_cache

#: Un intervalo cerrado.
Interval = tuple[float, float]

_TOLERANCE = 1e-9
#: Cuántas repeticiones seguidas sin hueco se miran antes de dar por hecho que no lo hay.
_MAX_CHAIN = 10_000


@dataclass(frozen=True, order=True)
class Repeated:
    """Un intervalo, o los que se repiten cada ``period`` (``inf``: solo uno) mientras empiecen
    hasta ``horizon``."""

    start: float
    end: float
    period: float = math.inf
    horizon: float = math.inf

    @property
    def last(self) -> float:
        """El número de la última repetición (``inf`` si no tiene fin, -1 si no hay ninguna)."""
        if self.period == math.inf:
            return 0
        if self.horizon == math.inf:
            return math.inf
        return math.floor((self.horizon + _TOLERANCE - self.start) / self.period)

    def nth(self, i: float) -> Interval:
        shift = i * self.period if i else 0.0
        return self.start + shift, self.end + shift

    def ending_from(self, time: float) -> Interval | None:
        """La primera repetición que acaba en ``time`` o después."""
        if self.end >= time - _TOLERANCE:
            i = 0
        elif self.period == math.inf:
            return None
        else:
            i = math.ceil((time - _TOLERANCE - self.end) / self.period)
        return self.nth(i) if i <= self.last else None

    def starting_from(self, time: float) -> Interval | None:
        """La primera repetición que empieza en ``time`` o después."""
        if self.start >= time - _TOLERANCE:
            i = 0
        elif self.period == math.inf:
            return None
        else:
            i = math.ceil((time - _TOLERANCE - self.start) / self.period)
        return self.nth(i) if i <= self.last else None

    def starting_until(self, time: float) -> Interval | None:
        """La última repetición que empieza en ``time`` o antes."""
        if self.start > time + _TOLERANCE or self.last < 0:
            return None
        if self.period == math.inf:
            return self.nth(0)
        i = math.floor((time + _TOLERANCE - self.start) / self.period)
        return self.nth(min(i, self.last))


@dataclass(frozen=True)
class Windows:
    """Una unión de intervalos. Con ``outside``, lo que queda fuera de ellos, con sus extremos:
    cuándo es falso el hecho. ``fact``: el número del hecho, si se consulta cierto y falso (dos
    hechos pueden tener los mismos intervalos)."""

    parts: tuple[Repeated, ...] = ()
    outside: bool = False
    fact: int = -1

    def complement(self) -> "Windows":
        return replace(self, outside=not self.outside)

    def delayed(self, start: float, end: float) -> float | None:
        """Desde cuándo, a partir de ``start``, puede caber en un intervalo algo que acaba en
        ``end`` o más tarde; ``None`` si no cabe en ninguno. Los intervalos que se tocan son
        uno."""
        since = self._hole(end) if self.outside else self._cover(start, end)
        return None if since is None else max(start, since)

    def until(self, time: float, reopened: bool = False) -> float:
        """Hasta cuándo dura el intervalo en que está ``time``. Fuera de una ventana de un solo
        instante, ``time`` es el hueco de antes o, con ``reopened``, el de después."""
        if self.outside:
            if reopened or time <= _TOLERANCE:  # antes del origen no hay ningún hueco
                time += 2 * _TOLERANCE
            found = [item for part in self.parts if (item := part.starting_from(time))]
            return min(found)[0] if found else math.inf
        latest = time
        for _ in range(_MAX_CHAIN):
            following = max(
                (item[1] for part in self.parts if (item := part.starting_until(latest))),
                default=latest,
            )
            if following <= latest + _TOLERANCE or following == math.inf:
                return max(latest, following)
            latest = following
        return math.inf

    def _cover(self, start: float, end: float) -> float | None:
        """Dónde empieza el primer intervalo que acaba en ``end`` o más tarde (o un instante
        anterior a ``start`` dentro de él)."""
        found = [item for part in self.parts if (item := part.ending_from(end)) is not None]
        if not found:
            return None
        since = min(found)[0]
        while since > start:  # hacia atrás, con los que lo tocan
            touching = [item for part in self.parts if (item := part.ending_from(since))]
            before = min(touching)[0]
            if before >= since - _TOLERANCE:
                break
            since = before
        return since

    @lru_cache(maxsize=4096)  # noqa: B019 - las ventanas viven lo que la tarea
    def _hole(self, end: float) -> float | None:
        """Dónde empieza el primer hueco que acaba en ``end`` o más tarde."""
        latest = 0.0
        for _ in range(_MAX_CHAIN):
            # Lo último que acaba de lo que empieza antes de end, o del intervalo que lo cubre.
            time = latest if latest >= end else end - 2 * _TOLERANCE
            found = [item[1] for part in self.parts if (item := part.starting_until(time))]
            following = max(found, default=0.0)
            if following <= latest + _TOLERANCE:
                return latest
            latest = following
            if latest == math.inf:
                return None
            if latest < end - _TOLERANCE:
                return latest
        return None  # no dejan huecos

    def intervals(self, limit: float) -> Iterator[Interval]:
        """Los intervalos que empiezan hasta ``limit``, en orden, unidos los que se tocan."""
        time = 0.0
        while True:
            found = [item for part in self.parts if (item := part.ending_from(time))]
            if not found or min(found)[0] > limit:
                return
            since, until = min(found)
            while True:  # hacia delante, con los que lo tocan
                before = min(until, limit)
                touching = [item for part in self.parts if (item := part.starting_until(before))]
                after = max(item[1] for item in touching)
                if after <= until + _TOLERANCE:
                    break
                until = after
            yield since, until
            if until > limit:
                return
            time = until + 2 * _TOLERANCE


def repeated(start: float, end: float, every: float, horizon: float = math.inf) -> Repeated:
    """Un intervalo que se repite, con ``every`` entre el fin de una vez y el principio de la
    siguiente. Si no hay nada entre medias, es uno solo."""
    item = Repeated(start, end, end - start + every, horizon)
    if end - start + every <= _TOLERANCE:  # un instante detrás de otro
        return Repeated(start, horizon)
    if every > _TOLERANCE or item.last < 0:
        return item
    return Repeated(start, math.inf if horizon == math.inf else item.nth(item.last)[1])


__all__ = ["Interval", "Repeated", "Windows", "repeated"]
