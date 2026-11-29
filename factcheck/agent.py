"""The fact-checking pipeline.

    speech text ──> 1. extract claims (model)
                    2. plan checks for each claim (model picks series, dates, numbers)
                    3. run checks on official data (plain Python)
                    4. verdict + explanation built only from the data (plain Python)

The model never does arithmetic and never writes the final numbers. If it
can't map a claim to an approved data series, the answer is "can't verify".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from . import catalog
from .checks import Check, Rating, Result, combine, run

# ---------------------------------------------------------------- schemas


class ExtractedClaim(BaseModel):
    quote: str = Field(description="The sentence(s) from the text, verbatim")
    claim: str = Field(description="The claim restated on its own, with names, places and time period filled in")
    has_number: bool = Field(description="True if the claim states or implies a specific number, rate, rank or 'record'")


class ExtractedClaims(BaseModel):
    claims: list[ExtractedClaim]


class Plan(BaseModel):
    checkable: bool = Field(description="True only if every key number can be tested with the approved series")
    reason: str = Field(description="One sentence: what will be checked, or why it can't be")
    checks: list[Check] = Field(default_factory=list)


# ---------------------------------------------------------------- prompts

def _catalog_text() -> str:
    lines = ["National series:"]
    lines += ["  " + s.describe() for s in catalog.NATIONAL]
    lines += [
        "",
        "State series (replace {code} with the two-letter postal code, e.g. WIUR = Wisconsin unemployment rate):",
        "  {code}UR: state unemployment rate [percent, monthly, BLS]",
        "  {code}NA: state total nonfarm payroll jobs [thousands of jobs, monthly, BLS]",
        "  {code}MFG: state manufacturing payroll jobs [thousands of jobs, monthly, BLS]",
        "  {code}POP: state resident population [people, annual, Census]",
        "  PPAA{code}{fips}000A156NCEN: state poverty rate [percent, annual, Census]. FIPS codes: "
        + ", ".join(f"{k}={v[1]}" for k, v in catalog.STATES.items()),
    ]
    return "\n".join(lines)


EXTRACT_SYSTEM = """You pull factual claims out of political speech so they can be fact-checked.

Return every sentence that asserts something checkable about the economy, jobs, prices, \
wages, debt, deficits, taxes, poverty, population or crime. Skip opinions, promises, \
jokes and applause lines. Keep the speaker's exact words in `quote`. In `claim`, restate \
it so it stands alone: who, where, which time period. Do not judge whether it's true."""


PLAN_SYSTEM = f"""You plan numeric fact-checks against official government data.

You get one claim, who said it, and the date it was made. Decide whether its numbers can be \
tested with the approved data series below, and if so, write the checks. A separate program \
runs the checks and does all the math, so never compute anything yourself and never guess \
what the data says.

APPROVED DATA SERIES (use these ids exactly; nothing else exists):
{_catalog_text()}

OPERATIONS:
- level: the value of a series at one time. `end` = the period (YYYY-MM-01) or omit for "now" \
(the latest data public on the claim date). For a calendar-year average of a monthly series, set \
start=YYYY-01-01 and end=YYYY-12-31.
- change: end value minus start value, in the series units. Jobs are in THOUSANDS (2.5 million jobs = 2500). \
Use a negative claimed_value for losses ("lost 3 million jobs" = -3000).
- pct_change: percent change from start to end (claimed_value 35 for "35 percent").
- extreme_since: "lowest/highest since YEAR" or "record low/high". claimed_value = that year; \
for "ever"/"in history"/"on record" use 1900. direction low/high.
- streak: "N straight months above/below X". threshold = X, direction above/below, claimed_value = N.
- state_rank: "No. N in the nation". series_id is a template like {{code}}UR or {{code}}NA, \
state = the state's code, rank_metric level/change/pct_change, direction best/worst, claimed_value = N. \
"Highest unemployment" = worst; "most jobs lost" = worst with change; "fastest job growth" = best with pct_change.
- ratio: one series divided by another, times multiplier (e.g. debt per person = GFDEBTN / POPTHM).
- gap: series_id minus denominator_id at the same time, same units (e.g. "2 points above the national \
unemployment rate" = NJUR minus UNRATE, claimed_value 2).

RULES:
1. Dates must make sense for the claim date. "Since the president took office" means from his \
first full month (Obama 2009-01, Trump 2017-01, Biden 2021-01; use January as the start, matching BLS \
practice). "Last year" means the calendar year before the claim date.
2. comparator: "more than"/"over" = more_than, "at least" = at_least, "nearly"/"almost" = nearly, \
"less than"/"under" = less_than, an exact figure = about.
3. Percent values are written as percents (9.1 not 0.091). Money is in dollars (14 trillion = 14000000000000).
4. If a claim has several numbers, write one check per number you can test. Skip pure context numbers.
5. Set checkable=false (and no checks) when the key number is: a forecast or estimate of the future; \
a budget, bill, CBO score or program cost; about a city, county or district; about a foreign country; \
about one company or project; about who voted for what; a poll; or simply not in the approved series. \
Also set checkable=false when the claim is mainly about cause or blame rather than the number itself. \
Saying "can't verify" is always better than forcing a check onto the wrong data.
6. Do not use a national series for a state claim, or a total series for a sub-group claim."""


def _plan_user(claim: str, speaker: str, when: str, context: str = "") -> str:
    extra = f"\nContext: {context}" if context else ""
    return f"Claim: {claim}\nSpeaker: {speaker}\nDate the claim was made: {when}{extra}"


# ---------------------------------------------------------------- pipeline

LABELS = {
    "accurate": "Accurate",
    "close": "Partly accurate",
    "inaccurate": "Inaccurate",
    "cannot_verify": "Can't verify",
}


@dataclass
class Verdict:
    claim: str
    date: str
    rating: Rating
    reason: str
    results: list[Result] = field(default_factory=list)
    error: Optional[str] = None

    def explanation(self) -> str:
        if self.rating == "cannot_verify":
            msg = f"Can't verify with official data. {self.reason}"
            if self.error:
                msg += f" ({self.error})"
            return msg
        parts = []
        for r in self.results:
            if r.rating == "cannot_verify":
                parts.append(f"One number could not be checked: {r.detail}")
                continue
            parts.append("; ".join(r.evidence) + f" → {LABELS[r.rating].lower()}.")
        return " ".join(parts)

    def sources(self) -> list[str]:
        return sorted({s for r in self.results for s in r.sources})

    def to_dict(self) -> dict:
        return {
            "claim": self.claim, "date": self.date, "rating": self.rating, "label": LABELS[self.rating],
            "reason": self.reason, "explanation": self.explanation(), "sources": self.sources(),
            "checks": [r.check.model_dump(exclude_none=True) for r in self.results if r.check],
            "computed": [r.actual for r in self.results],
            "error": self.error,
        }


def check_claim(llm, claim: str, when: str, speaker: str = "unknown", context: str = "") -> Verdict:
    """Fact-check one claim made on date `when` (YYYY-MM-DD)."""
    try:
        plan = llm.parse(PLAN_SYSTEM, _plan_user(claim, speaker, when, context), Plan)
    except Exception as e:  # model error, refusal, invalid JSON: never guess
        return Verdict(claim, when, "cannot_verify", "The model could not produce a valid plan.", error=str(e)[:200])
    if not plan.checkable or not plan.checks:
        return Verdict(claim, when, "cannot_verify", plan.reason)
    results = [run(c, as_of=when) for c in plan.checks]
    return Verdict(claim, when, combine(results), plan.reason, results)


def extract_claims(llm, text: str, max_chars: int = 12000) -> list[ExtractedClaim]:
    """Split long speeches into chunks on paragraph breaks and extract from each."""
    chunks, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) > max_chars and cur:
            chunks.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        chunks.append(cur)
    out: list[ExtractedClaim] = []
    for ch in chunks:
        out.extend(llm.parse(EXTRACT_SYSTEM, ch, ExtractedClaims).claims)
    return out


def check_speech(llm, text: str, when: str, speaker: str) -> list[tuple[ExtractedClaim, Verdict]]:
    claims = [c for c in extract_claims(llm, text) if c.has_number]
    return [(c, check_claim(llm, c.claim, when, speaker)) for c in claims]
