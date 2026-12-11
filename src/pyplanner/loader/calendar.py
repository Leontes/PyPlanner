"""El calendario de HPDL: ``:customization`` y las fechas.

Dentro del planificador, un instante es un número: cuántas unidades de tiempo (``:time-unit``) han
pasado desde el principio (``:time-start``). Este módulo convierte las fechas de un problema en
esos números, y al revés.

* **Unidades.** De ``:seconds`` a ``:days`` duran siempre lo mismo. ``:months`` y ``:years`` son
  los del calendario: del 1 de enero al 1 de marzo hay 2 meses, y una fracción lo es del mes en
  que cae. (En SIADEX, un año son 365 días, y un mes, por un fallo, 60 segundos.)
* **Formato** (``:time-format``): el de ``strftime`` de C.
* **Horizonte:** hasta cuándo se repiten las ventanas periódicas. ``:time-horizon-limit`` es un
  instante, y ``:time-horizon-relative``, cuánto después del principio. Sin él, no tienen fin. No
  limita las acciones (en SIADEX tampoco).

Lo que dice el problema manda sobre lo que dice el dominio, clave por clave. Las fechas no llevan
zona horaria ni cambian con la hora de verano.
"""

import calendar
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

#: Lo que dura cada unidad fija, en segundos.
_SECONDS = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}
_MONTHS = {"months": 1, "years": 12}
#: Abreviaturas de ``strftime`` que Python no sabe leer.
_SHORTHANDS = {"%T": "%H:%M:%S", "%R": "%H:%M", "%D": "%m/%d/%y", "%F": "%Y-%m-%d"}

#: Un instante escrito: un número o una fecha.
TimeValue = float | str


class CalendarError(ValueError):
    """Una fecha que no se puede leer, o a la que le falta algo de ``:customization``."""


@dataclass(frozen=True)
class Calendar:
    """Cómo se pasa de fechas a instantes.

    Attributes:
        unit: la unidad de tiempo (``"minutes"``…).
        format: el formato de las fechas.
        start: la fecha del instante 0.
        horizon: el último instante en que puede empezar una ventana periódica.
    """

    unit: str | None = None
    format: str | None = None
    start: datetime | None = None
    horizon: float | None = None

    @classmethod
    def of(cls, customization: Mapping[str, TimeValue]) -> "Calendar":
        """El calendario de ``:customization`` (las claves, como en el JSON)."""
        unit = customization.get("time_unit")
        written = customization.get("time_format")
        result = cls(str(unit) if unit else None, str(written) if written else None)
        start = customization.get("time_start")
        if isinstance(start, str):
            result = cls(result.unit, result.format, result.parsed(start))
        elif start:
            raise CalendarError(":time-start tiene que ser una fecha, o 0")
        limits = []
        if (limit := customization.get("time_horizon_limit")) is not None:
            limits.append(result.instant(limit))
        if (relative := customization.get("time_horizon_relative")) is not None:
            if isinstance(relative, str):
                raise CalendarError(
                    ":time-horizon-relative es una cantidad de tiempo, no una fecha"
                )
            limits.append(float(relative))
        return cls(result.unit, result.format, result.start, min(limits, default=None))

    def parsed(self, text: str) -> datetime:
        """La fecha escrita en ``text``."""
        if self.format is None:
            raise CalendarError(f'la fecha "{text}" necesita un :time-format en :customization')
        pattern = self.format
        for shorthand, full in _SHORTHANDS.items():
            pattern = pattern.replace(shorthand, full)
        try:
            return datetime.strptime(text.strip(), pattern.strip()).replace(tzinfo=None)
        except ValueError:
            raise CalendarError(
                f'la fecha "{text}" no tiene el formato "{self.format}", o no existe'
            ) from None

    def instant(self, value: TimeValue) -> float:
        """El instante de un número o de una fecha."""
        if not isinstance(value, str):
            return float(value)
        date = self.parsed(value)
        if self.start is None:
            raise CalendarError(f'la fecha "{value}" necesita un :time-start en :customization')
        if self.unit is None:
            raise CalendarError(f'la fecha "{value}" necesita un :time-unit en :customization')
        if self.unit in _SECONDS:
            return (date - self.start).total_seconds() / _SECONDS[self.unit]
        whole = (date.year - self.start.year) * 12 + date.month - self.start.month
        while _later(self.start, whole) > date:
            whole -= 1
        since, until = _later(self.start, whole), _later(self.start, whole + 1)
        return (whole + (date - since) / (until - since)) / _MONTHS[self.unit]

    def date(self, instant: float) -> datetime | None:
        """La fecha de un instante, al segundo, o ``None`` si el calendario no las tiene."""
        if self.start is None or self.unit is None:
            return None
        if self.unit in _SECONDS:
            seconds = round(instant * _SECONDS[self.unit])
            return self.start + timedelta(seconds=seconds)
        months = instant * _MONTHS[self.unit]
        whole = int(months + 1e-9)
        since, until = _later(self.start, whole), _later(self.start, whole + 1)
        seconds = round((until - since).total_seconds() * max(0.0, months - whole))
        return since + timedelta(seconds=seconds)


def _later(date: datetime, months: int) -> datetime:
    """La misma fecha ``months`` meses después (el último día del mes, si no llega)."""
    years, month = divmod(date.month - 1 + months, 12)
    year = date.year + years
    last = calendar.monthrange(year, month + 1)[1]
    return date.replace(year=year, month=month + 1, day=min(date.day, last))


__all__ = ["Calendar", "CalendarError", "TimeValue"]
