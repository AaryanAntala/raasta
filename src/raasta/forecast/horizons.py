"""Forecast horizons, including the monsoon onset and end (PLAN §8.6, §8.14)."""

from __future__ import annotations

import calendar
from datetime import date

DAYS_PER_MONTH = 30.4375


def months_between(d0: date, d1: date) -> int:
    """Whole months between two dates (rounded half up) from the day count."""
    return int((d1 - d0).days / DAYS_PER_MONTH + 0.5)


def monsoon_horizons(as_of: date, onset_month: int, end_month: int) -> tuple[int, int]:
    """``(months_to_onset, months_to_end)`` for the next monsoon.

    If ``as_of`` is before this year's onset, the next monsoon is this year's; if it falls during or
    after this year's monsoon, it is next year's (the forecast and the pre-monsoon scenario look
    ahead, not at the monsoon in progress). The season runs from the 1st of ``onset_month`` to the
    last day of ``end_month``.
    """
    if end_month < onset_month:
        raise ValueError("a monsoon spanning the new year is not supported")
    year = as_of.year if as_of < date(as_of.year, onset_month, 1) else as_of.year + 1
    onset = date(year, onset_month, 1)
    end = date(year, end_month, calendar.monthrange(year, end_month)[1])
    return months_between(as_of, onset), months_between(as_of, end)


def horizon_table(horizons_months: list[int], monsoon: tuple[int, int]) -> list[tuple[str, int]]:
    """``(label, months)`` for the standard horizons followed by the monsoon ones."""
    rows = [(str(m), m) for m in horizons_months]
    rows.append(("monsoon_onset", monsoon[0]))
    rows.append(("monsoon_end", monsoon[1]))
    return rows
