"""The fixed set of checks the agent can run, and the rules for scoring them.

The model fills in a `Check` (which series, which dates, what number was
claimed). Everything below is deterministic: same inputs, same verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import catalog, fred
from .fred import DataError

Operation = Literal["level", "change", "pct_change", "extreme_since", "streak", "state_rank", "ratio", "gap"]
Comparator = Literal["about", "more_than", "less_than", "at_least", "nearly", "exactly"]
Rating = Literal["accurate", "close", "inaccurate", "cannot_verify"]


class Check(BaseModel):
    """One numeric check, as planned by the model."""

    operation: Operation
    series_id: str = Field(description="Catalog series id, or a state template id like '{code}UR' for state_rank")
    claimed_value: float = Field(description="The number the speaker said, in the series units (percent as 9.1, not 0.091)")
    comparator: Comparator = "about"
    start: Optional[str] = Field(None, description="YYYY-MM-DD start of the period, if the claim covers a span")
    end: Optional[str] = Field(None, description="YYYY-MM-DD end of the period; omit to mean 'latest data at claim time'")
    # extreme_since: "low" or "high"; streak: "above" or "below"; state_rank: "best" or "worst"
    direction: Optional[Literal["low", "high", "above", "below", "best", "worst"]] = None
    threshold: Optional[float] = Field(None, description="streak only: the level the series stayed above/below")
    rank_metric: Optional[Literal["level", "change", "pct_change"]] = None
    state: Optional[str] = Field(None, description="state_rank only: two-letter code of the state being ranked")
    denominator_id: Optional[str] = Field(None, description="ratio: series to divide by; gap: series to subtract")
    multiplier: float = Field(1.0, description="ratio only: multiply the ratio by this (e.g. 100 for percent)")


@dataclass
class Result:
    check: Check
    rating: Rating
    actual: Optional[float] = None
    detail: str = ""
    evidence: list[str] = field(default_factory=list)  # human-readable data points with dates
    sources: list[str] = field(default_factory=list)


def _fmt(x: float, units: str) -> str:
    if units == "percent":
        return f"{x:.1f}%"
    if units.startswith("dollars") and abs(x) >= 1e9:
        return f"${x / 1e12:.2f} trillion" if abs(x) >= 1e12 else f"${x / 1e9:.1f} billion"
    if units.startswith("dollars"):
        return f"${x:,.2f}"
    if units == "thousands of jobs":
        return f"{x * 1000:,.0f} jobs"
    if units == "thousands of people":
        return f"{x * 1000:,.0f} people"
    if units == "people":
        return f"{x:,.0f} people"
    return f"{x:,.2f} {units}"


def _paired_points(a_id: str, b_id: str, end: Optional[str], as_of: str) -> tuple[fred.Point, fred.Point]:
    """Latest values of two series for the SAME period. National data often comes out
    before state data, so the newest month of each can differ."""
    a = _end_point(a_id, end, as_of)
    b = _end_point(b_id, end, as_of)
    if a.period != b.period:
        common = min(a.period, b.period)
        a = fred.value_at(a_id, common, as_of=as_of)
        b = fred.value_at(b_id, common, as_of=as_of)
    return a, b


def _end_point(series_id: str, end: Optional[str], as_of: str) -> fred.Point:
    if end:
        return fred.value_at(series_id, end, as_of=as_of)
    return fred.latest(series_id, as_of)


def _score_number(actual: float, claimed: float, comparator: Comparator, is_rate: bool) -> Rating:
    """Is `claimed` a fair description of `actual`?

    Politicians round. "More than 22 million" for 22.7 million is fine, and
    "9 percent" for 9.4 percent is fine. Rates are judged in percentage points,
    everything else in relative error.
    """
    if actual < 0 and claimed < 0:
        # "A deficit of more than $1 trillion": compare sizes, so more_than still means bigger.
        actual, claimed = -actual, -claimed
    if comparator in ("more_than", "at_least"):
        if actual >= claimed * 0.98 - (0.1 if is_rate else 0):
            return "accurate"
    elif comparator == "less_than":
        if actual <= claimed * 1.02 + (0.1 if is_rate else 0):
            return "accurate"
    elif comparator == "nearly":
        lo = claimed - 1.0 if is_rate else claimed * 0.85
        hi = claimed + 0.15 if is_rate else claimed * 1.03
        if lo <= actual <= hi:
            return "accurate"

    if is_rate:
        gap = abs(actual - claimed)
        if gap <= 0.3 or (actual and gap / abs(actual) <= 0.05):
            return "accurate"
        if gap <= 1.0 or (actual and gap / abs(actual) <= 0.15):
            return "close"
        return "inaccurate"

    if actual == 0:
        return "accurate" if claimed == 0 else "inaccurate"
    rel = abs(actual - claimed) / abs(actual)
    if comparator == "exactly":
        return "accurate" if rel <= 0.01 else ("close" if rel <= 0.1 else "inaccurate")
    if rel <= 0.06:
        return "accurate"
    if rel <= 0.20:
        return "close"
    return "inaccurate"


def run(check: Check, as_of: str) -> Result:
    """Run one check against data that was public on `as_of` (the claim date)."""
    try:
        return _run(check, as_of)
    except (DataError, KeyError, ValueError) as e:
        return Result(check, "cannot_verify", detail=str(e))


def _run(c: Check, as_of: str) -> Result:
    op = c.operation
    if op == "state_rank":
        return _state_rank(c, as_of)

    spec = catalog.get(c.series_id)
    is_rate = spec.kind == "rate"
    src = [spec.url]

    if op == "level":
        if c.start and c.end and c.start[:4] == c.end[:4] and c.start[5:] == "01-01" and c.end[5:] == "12-31" \
                and spec.freq in ("monthly", "weekly", "quarterly"):
            year = int(c.start[:4])
            actual = fred.annual_average(c.series_id, year)
            ev = [f"{spec.title}, {year} average: {_fmt(actual, spec.units)}"]
        else:
            p = _end_point(c.series_id, c.end, as_of)
            actual = p.value
            ev = [f"{spec.title}, {p.period:%b %Y}: {_fmt(actual, spec.units)}"]
        return Result(c, _score_number(actual, c.claimed_value, c.comparator, is_rate), actual,
                      evidence=ev, sources=src)

    if op in ("change", "pct_change"):
        if not c.start:
            raise ValueError("A change needs a start date")
        a = fred.value_at(c.series_id, c.start, as_of=None)
        b = _end_point(c.series_id, c.end, as_of)
        if b.period <= a.period:
            raise DataError("End of period is not after the start")
        if op == "change":
            actual = b.value - a.value
            # A change in a rate is in points; treat it like a level, not a rate band.
            rating = _score_number(actual, c.claimed_value, c.comparator, is_rate)
            shown = _fmt(actual, spec.units) if not is_rate else f"{actual:+.1f} points"
        else:
            actual = (b.value - a.value) / a.value * 100
            rating = _score_number(actual, c.claimed_value, c.comparator, True)
            shown = f"{actual:+.1f}%"
        ev = [f"{spec.title}, {a.period:%b %Y}: {_fmt(a.value, spec.units)}",
              f"{spec.title}, {b.period:%b %Y}: {_fmt(b.value, spec.units)}",
              f"Change: {shown}"]
        # A sign error ("lost" vs "gained") is always wrong, however close the size.
        if c.claimed_value and actual and (actual > 0) != (c.claimed_value > 0):
            rating = "inaccurate"
        return Result(c, rating, actual, evidence=ev, sources=src)

    if op == "extreme_since":
        if c.direction not in ("low", "high"):
            raise ValueError("extreme_since needs direction low or high")
        p = _end_point(c.series_id, c.end, as_of)
        s = fred.load(c.series_id)
        s = s[s.index <= pd.Timestamp(p.period)]
        # "Lowest in 50 years" is about the recent low, not only the latest month: monthly
        # data wobbles, so a tie or a slightly better value a few months earlier must not
        # count as "since this year". Use the extreme of the claim's window (start..end,
        # or the 12 months up to the latest data) and search only before that window.
        win_start = pd.Timestamp(c.start) if c.start else pd.Timestamp(p.period) - pd.DateOffset(months=11)
        window = s[s.index >= win_start]
        if window.empty:
            window = s.iloc[-1:]
        ext_date = window.idxmin() if c.direction == "low" else window.idxmax()
        ext_value = float(window.loc[ext_date])
        p = fred.Point(ext_date.date(), ext_value)
        s = s[s.index < window.index[0]]
        if c.direction == "low":
            beyond = s[s <= p.value]  # earlier periods that were as low or lower
        else:
            beyond = s[s >= p.value]
        if beyond.empty:
            since_year = s.index[0].year if not s.empty else p.period.year
            note = f"the {'lowest' if c.direction == 'low' else 'highest'} since records began in {since_year}"
        else:
            since_year = beyond.index[-1].year
            note = f"the {'lowest' if c.direction == 'low' else 'highest'} since {since_year}"
        claimed_year = int(c.claimed_value)
        span = max(p.period.year - since_year, 1)
        gap = abs(claimed_year - since_year)
        if beyond.empty and claimed_year <= since_year:
            rating = "accurate"  # "ever" / "on record" claims
        elif gap <= max(1, 0.1 * span):
            rating = "accurate"
        elif gap <= max(3, 0.3 * span):
            rating = "close"
        else:
            rating = "inaccurate"
        ev = [f"{spec.title}, {p.period:%b %Y}: {_fmt(p.value, spec.units)}, which was {note}"]
        return Result(c, rating, float(since_year), evidence=ev, sources=src)

    if op == "streak":
        if c.direction not in ("above", "below") or c.threshold is None:
            raise ValueError("streak needs direction above/below and a threshold")
        p = _end_point(c.series_id, c.end, as_of)
        s = fred.load(c.series_id)
        s = s[s.index <= pd.Timestamp(p.period)]
        hit = (s >= c.threshold) if c.direction == "above" else (s <= c.threshold)
        n = 0
        for v in reversed(hit.tolist()):
            if not v:
                break
            n += 1
        rating = _score_number(n, c.claimed_value, c.comparator, False)
        ev = [f"{spec.title} was {c.direction} {c.threshold} for {n} straight periods up to {p.period:%b %Y}"]
        return Result(c, rating, float(n), evidence=ev, sources=src)

    if op == "ratio":
        if not c.denominator_id:
            raise ValueError("ratio needs a denominator series")
        den = catalog.get(c.denominator_id)
        a, b = _paired_points(c.series_id, c.denominator_id, c.end, as_of)
        actual = a.value / b.value * c.multiplier
        rating = _score_number(actual, c.claimed_value, c.comparator, False)
        ev = [f"{spec.title}, {a.period:%b %Y}: {_fmt(a.value, spec.units)}",
              f"{den.title}, {b.period:%b %Y}: {_fmt(b.value, den.units)}",
              f"Ratio: {actual:,.2f}"]
        return Result(c, rating, actual, evidence=ev, sources=src + [den.url])

    if op == "gap":
        # e.g. "New Jersey's unemployment is two points above the national rate"
        if not c.denominator_id:
            raise ValueError("gap needs a second series to compare against")
        other = catalog.get(c.denominator_id)
        if other.units != spec.units:
            raise ValueError("gap needs two series in the same units")
        a, b = _paired_points(c.series_id, c.denominator_id, c.end, as_of)
        actual = a.value - b.value
        rating = _score_number(actual, c.claimed_value, c.comparator, is_rate)
        if c.claimed_value and actual and (actual > 0) != (c.claimed_value > 0):
            rating = "inaccurate"
        ev = [f"{spec.title}, {a.period:%b %Y}: {_fmt(a.value, spec.units)}",
              f"{other.title}, {b.period:%b %Y}: {_fmt(b.value, other.units)}",
              f"Gap: {actual:+.1f}" + (" points" if is_rate else "")]
        return Result(c, rating, actual, evidence=ev, sources=src + [other.url])

    raise ValueError(f"Unknown operation {op}")


def _state_rank(c: Check, as_of: str) -> Result:
    if not c.state or c.state not in catalog.STATES:
        raise ValueError("state_rank needs a valid two-letter state")
    template = c.series_id
    if "{code}" not in template:
        raise ValueError("state_rank needs a template like '{code}UR'")
    metric = c.rank_metric or "level"
    scores = {}
    for code in catalog.STATES:
        if code == "DC":
            continue  # rankings are "among the 50 states"
        sid = catalog.state_id(template, code)
        b = _end_point(sid, c.end, as_of)
        if metric == "level":
            scores[code] = b.value
        else:
            if not c.start:
                raise ValueError("A ranked change needs a start date")
            a = fred.value_at(sid, c.start)
            if a.period >= b.period:
                raise ValueError("The ranked period has no data after its start date")
            scores[code] = (b.value - a.value) if metric == "change" else (b.value - a.value) / a.value * 100
    # "best" means highest value unless the series is something where low is good
    lower_is_better = template.endswith("UR")
    higher_first = (c.direction != "worst") != lower_is_better
    order = sorted(scores, key=lambda k: scores[k], reverse=higher_first)
    # Ties share the better rank (three states tied for lowest are all No. 1). Compare on
    # the published one-decimal values so float noise doesn't break ties.
    nd = 1 if metric == "level" else 6
    r = {k: round(v, nd) for k, v in scores.items()}
    better = [k for k in r if (r[k] > r[c.state] if higher_first else r[k] < r[c.state])]
    rank = len(better) + 1
    claimed = int(c.claimed_value)
    if c.comparator in ("less_than", "nearly"):  # "one of the 10 lowest", "nearly the top"
        miss = max(0, rank - claimed)
    elif c.comparator in ("more_than", "at_least"):
        miss = max(0, claimed - rank)
    else:
        miss = abs(rank - claimed)
    rating: Rating = "accurate" if miss == 0 else ("close" if miss <= 2 else "inaccurate")
    spec = catalog.get(catalog.state_id(template, c.state))
    ev = [f"{catalog.STATES[c.state][0]} ranked No. {rank} of 50 ({c.direction or 'best'} first) on "
          f"{metric.replace('_', ' ')} of {spec.title.split(' ', 1)[1] if ' ' in spec.title else spec.title}",
          "Top 3: " + ", ".join(f"{k} ({scores[k]:.1f})" for k in order[:3])]
    return Result(c, rating, float(rank), evidence=ev, sources=[spec.url])


def combine(results: list[Result]) -> Rating:
    """Several numbers in one claim: all must hold for 'accurate'."""
    rated = [r.rating for r in results if r.rating != "cannot_verify"]
    if not rated or len(rated) < len(results) / 2:
        return "cannot_verify"
    if all(r == "accurate" for r in rated):
        return "accurate"
    if all(r == "inaccurate" for r in rated):
        return "inaccurate"
    return "close"
