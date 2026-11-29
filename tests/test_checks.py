"""Checks against well-documented facts, so the math layer is trustworthy
before any language model touches it. Needs network the first time (FRED)."""

from factcheck.checks import Check, combine, run, _score_number
from factcheck import fred


def test_publication_lag_hides_unreleased_data():
    # January 2012 jobs report came out Feb 3, 2012. On Feb 1 it wasn't public yet.
    assert fred.latest("UNRATE", "2012-02-01").period.isoformat() == "2011-12-01"
    assert fred.latest("UNRATE", "2012-02-14").period.isoformat() == "2012-01-01"


def test_unemployment_above_8_percent_streak():
    # Widely reported in early 2012: 36 straight months above 8% (Feb 2009 - Jan 2012).
    c = Check(operation="streak", series_id="UNRATE", claimed_value=36, direction="above", threshold=8.0)
    r = run(c, as_of="2012-02-14")
    assert r.actual == 36 and r.rating == "accurate"


def test_clinton_era_job_growth():
    # "22 million new jobs in the 1990s" (Clinton years, Jan 1993 - Jan 2001), about 22.7M by today's data.
    c = Check(operation="change", series_id="PAYEMS", claimed_value=22000, comparator="more_than",
              start="1993-01-01", end="2001-01-01")
    r = run(c, as_of="2008-01-25")
    assert 22000 < r.actual < 23500 and r.rating == "accurate"


def test_sign_error_is_inaccurate():
    c = Check(operation="change", series_id="PAYEMS", claimed_value=-5000, start="1993-01-01", end="2001-01-01")
    assert run(c, as_of="2008-01-25").rating == "inaccurate"


def test_rate_rounding_bands():
    assert _score_number(9.4, 9.0, "about", True) == "accurate"  # normal rounding
    assert _score_number(9.8, 9.0, "about", True) == "close"
    assert _score_number(9.1, 9.0, "about", True) == "accurate"
    assert _score_number(6.0, 9.0, "about", True) == "inaccurate"
    assert _score_number(22.7e6, 22e6, "more_than", False) == "accurate"
    assert _score_number(19e6, 22e6, "more_than", False) == "close"


def test_black_unemployment_record_low_2018():
    # May 2018: Black unemployment hit 5.9%, lowest since the series began in 1972 (later revised slightly).
    c = Check(operation="extreme_since", series_id="LNS14000006", claimed_value=1972, direction="low",
              end="2018-05-01")
    r = run(c, as_of="2018-07-01")
    assert r.rating == "accurate"


def test_unknown_series_cannot_verify():
    c = Check(operation="level", series_id="MADE_UP", claimed_value=5)
    assert run(c, as_of="2015-01-01").rating == "cannot_verify"


def test_state_rank_unemployment():
    # Nov 2020-ish facts change with revisions, so just check the mechanics: the state with the
    # lowest rate is ranked No. 1 "best".
    c = Check(operation="state_rank", series_id="{code}UR", claimed_value=1, state="ND", direction="best",
              end="2015-06-01")
    r = run(c, as_of="2015-08-01")
    assert r.rating in ("accurate", "close") and r.actual <= 3


def test_combine():
    from factcheck.checks import Result
    a = Result(None, "accurate"); i = Result(None, "inaccurate"); n = Result(None, "cannot_verify")
    assert combine([a, a]) == "accurate"
    assert combine([a, i]) == "close"
    assert combine([n, n]) == "cannot_verify"


def test_extreme_since_ignores_recent_wobble():
    # Women's unemployment hit 3.5% in Apr 2019, the lowest since 1953. In Jul 2019 it was 3.7%,
    # so judging only the latest month used to report "lowest since 2019". The recent low counts.
    c = Check(operation="extreme_since", series_id="LNS14000002", claimed_value=1953, direction="low")
    r = run(c, as_of="2019-08-27")
    assert r.actual == 1953 and r.rating == "accurate"


def test_ratio_compares_same_month():
    # On Oct 11, 2018 the national September rate (3.7%) was out but Pennsylvania's was not.
    # Both sides must use August 2018.
    c = Check(operation="ratio", series_id="PAUR", denominator_id="UNRATE", claimed_value=120,
              multiplier=100)
    r = run(c, as_of="2018-10-11")
    assert "Aug 2018" in r.evidence[0] and "Aug 2018" in r.evidence[1]


def test_state_rank_respects_one_of_the_lowest():
    # Feb 2020: Iowa's 2.8% was among the 10 lowest state unemployment rates.
    c = Check(operation="state_rank", series_id="{code}UR", claimed_value=10, comparator="less_than",
              state="IA", end="2020-02-01")
    r = run(c, as_of="2020-04-07")
    assert r.actual <= 10 and r.rating == "accurate"
