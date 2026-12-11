"""Las ventanas de HPDL como uniones de intervalos, y el calendario de las fechas."""

import math
import random
from datetime import datetime

import pytest

from pyplanner.grounding.windows import Interval, Repeated, Windows, repeated
from pyplanner.loader.calendar import Calendar, CalendarError

INF = math.inf


def test_first_window_that_fits() -> None:
    windows = Windows((Repeated(10, 20), Repeated(30, 35)))
    assert windows.delayed(0, 5) == 10  # se retrasa hasta que se abre
    assert windows.delayed(12, 20) == 12  # los extremos cuentan
    assert windows.delayed(16, 21) == 30  # no cabe en la primera
    assert windows.delayed(31, 36) is None
    outside = windows.complement()
    assert outside.delayed(0, 10) == 0 and outside.delayed(8, 11) == 20
    assert outside.delayed(33, 100) == 35


def test_periodic_windows_have_no_end() -> None:
    # De 8 a 16, cada día.
    shift = Windows((repeated(8, 16, 16),))
    assert shift.delayed(0, 8) == 8
    assert shift.delayed(14, 20) == 32
    assert shift.delayed(24_000_010, 24_000_020) == 24_000_032
    assert list(shift.intervals(40)) == [(8, 16), (32, 40)]
    until_day_2 = Windows((repeated(8, 16, 16, horizon=47),))
    assert until_day_2.delayed(41, 42) is None


def test_touching_windows_are_one() -> None:
    assert Windows((Repeated(10, 20), Repeated(20, 30))).delayed(12, 28) == 12
    assert Windows((Repeated(10, 20), Repeated(15, 30))).delayed(8, 27) == 10
    # Dos turnos que se relevan no dejan ningún hueco.
    always = Windows((repeated(0, 12, 12), repeated(12, 24, 12)))
    assert always.complement().delayed(0, 1) is None
    assert repeated(5, 8, 0) == Repeated(5, INF)
    assert repeated(5, 5, 0, horizon=9) == Repeated(5, 9)


def test_how_long_a_fact_lasts() -> None:
    windows = Windows((repeated(8, 16, 16), Repeated(16, 18)))
    assert windows.until(10) == 18 and windows.until(33) == 40
    assert windows.complement().until(20) == 32
    assert Windows((Repeated(3, 4),)).complement().until(5) == INF


def merged_until(parts: list[Repeated], limit: int) -> list[Interval]:
    """Los intervalos que empiezan hasta ``limit``, uno a uno, unidos los que se tocan."""
    merged: list[Interval] = []
    occurrences = [p.nth(i) for p in parts for i in range(200) if i <= p.last]
    for start, end in sorted(o for o in occurrences if o[0] <= limit):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def test_windows_against_their_definition() -> None:
    r = random.Random(7)
    for _ in range(800):
        horizon = r.choice([INF, r.randint(0, 40)])
        parts = [Repeated(a, a + r.randint(0, 6)) for a in r.sample(range(25), r.randint(0, 3))]
        for _ in range(r.randint(0, 2)):
            first, length = r.randint(0, 10), r.randint(0, 5)
            parts.append(repeated(first, first + length, r.randint(1, 4), horizon))
        merged = merged_until(parts, 200)
        for limit in (r.randint(0, 30), 50):
            assert list(Windows(tuple(parts)).intervals(limit)) == merged_until(parts, limit)
        ends = [0.0, *(end for _, end in merged)]
        starts = [*(start for start, _ in merged), INF]
        holes = [(a, b) for a, b in zip(ends, starts, strict=True) if b > 0]
        if any(p.last == INF for p in parts):
            holes.pop()  # las ventanas siguen: lo que hay tras la última calculada no es un hueco
        windows = Windows(tuple(parts))
        for _ in range(4):
            start = r.randint(0, 40)
            end = start + r.randint(0, 7)
            for side, intervals in ((windows, merged), (windows.complement(), holes)):
                expected = next((max(start, a) for a, b in intervals if b >= end), None)
                assert side.delayed(start, end) == expected, (parts, side.outside, start, end)


# --- El calendario -------------------------------------------------------------------------------


def calendar(unit: str, **more: float | str) -> Calendar:
    return Calendar.of(
        {
            "time_unit": unit,
            "time_format": "%d/%m/%Y %H:%M:%S",
            "time_start": "01/01/2027 08:00:00",
            **more,
        }
    )


@pytest.mark.parametrize(
    ("unit", "date", "instant"),
    [
        ("seconds", "01/01/2027 08:01:00", 60),
        ("minutes", "02/01/2027 08:00:00", 1440),
        ("hours", "01/01/2027 20:00:00", 12),
        ("days", "04/01/2027 20:00:00", 3.5),
        ("months", "01/03/2027 08:00:00", 2),
        ("months", "15/02/2027 08:00:00", 1.5),
        ("years", "01/07/2028 08:00:00", 1.5),
    ],
)
def test_dates_are_instants(unit: str, date: str, instant: float) -> None:
    dates = calendar(unit)
    assert dates.instant(date) == pytest.approx(instant)
    assert dates.date(instant) == datetime.strptime(date, "%d/%m/%Y %H:%M:%S")


def test_horizon() -> None:
    assert calendar("hours", time_horizon_limit="03/01/2027 08:00:00").horizon == 48
    assert calendar("hours", time_horizon_limit=100, time_horizon_relative=30).horizon == 30
    assert calendar("hours").horizon is None


def test_c_formats() -> None:
    dates = Calendar.of(
        {"time_unit": "hours", "time_format": " %F %T", "time_start": "2027-01-01 00:00:00"}
    )
    assert dates.instant("2027-01-02 06:00:00") == 30


@pytest.mark.parametrize(
    ("customization", "date", "message"),
    [
        ({}, "01/01/2027", ":time-format"),
        ({"time_format": "%d/%m/%Y"}, "01/01/2027", ":time-start"),
        ({"time_format": "%d/%m/%Y", "time_start": "01/01/2027"}, "02/01/2027", ":time-unit"),
        ({"time_format": "%d/%m/%Y"}, "31/02/2027", "no existe"),
        ({"time_start": 5}, "", ":time-start"),
        (
            {"time_format": "%d/%m/%Y", "time_horizon_relative": "01/01/2027"},
            "",
            ":time-horizon-relative",
        ),
    ],
)
def test_wrong_dates(customization: dict[str, float | str], date: str, message: str) -> None:
    with pytest.raises(CalendarError, match=message):
        Calendar.of(customization).instant(date)
