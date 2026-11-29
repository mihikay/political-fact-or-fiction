"""Pipeline wiring with a stand-in model (no API calls)."""
from factcheck.agent import Plan, check_claim
from factcheck.checks import Check


class FakeLLM:
    def __init__(self, plan): self.plan = plan
    def parse(self, system, user, schema, max_tokens=0): return self.plan


def test_checkable_claim_gets_verdict_with_sources():
    plan = Plan(checkable=True, reason="Jobs change in the 1990s", checks=[
        Check(operation="change", series_id="PAYEMS", claimed_value=22000, comparator="more_than",
              start="1993-01-01", end="2001-01-01")])
    v = check_claim(FakeLLM(plan), "We created more than 22 million jobs", "2008-01-25")
    assert v.rating == "accurate"
    assert "fred.stlouisfed.org/series/PAYEMS" in v.sources()[0]
    assert "jobs" in v.explanation()


def test_uncheckable_claim_says_cannot_verify():
    v = check_claim(FakeLLM(Plan(checkable=False, reason="This is a CBO forecast.")), "x", "2010-01-01")
    assert v.rating == "cannot_verify" and "forecast" in v.explanation()


def test_model_failure_never_guesses():
    class Broken:
        def parse(self, *a, **k): raise RuntimeError("boom")
    assert check_claim(Broken(), "x", "2010-01-01").rating == "cannot_verify"


def test_bad_series_from_model_is_caught():
    plan = Plan(checkable=True, reason="r", checks=[Check(operation="level", series_id="NOPE", claimed_value=1)])
    assert check_claim(FakeLLM(plan), "x", "2010-01-01").rating == "cannot_verify"


def test_deficit_magnitude():
    plan = Plan(checkable=True, reason="r", checks=[Check(operation="level", series_id="FYFSD",
                claimed_value=-1e12, comparator="more_than", end="2009-09-30")])
    assert check_claim(FakeLLM(plan), "deficit topped $1 trillion in 2009", "2011-07-01").rating == "accurate"
