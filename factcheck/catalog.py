"""The list of official data series the agent is allowed to use.

Every series here lives on FRED (Federal Reserve Bank of St. Louis), which
republishes data from BLS, BEA, Census, EIA and Treasury. Keeping a fixed,
hand-checked list is a guardrail: the model can only pick from series we know
exist and whose units we understand, so it can't invent a data source.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# How long after the end of a period the number is usually published.
# Used so we only compare a claim to data that existed on the day it was made.
# National jobs numbers come out about a week after the month ends, CPI about
# two weeks, state numbers about three weeks, GDP about a month after the
# quarter, and annual Census figures the following September.
LAG_DAYS = {"weekly": 3, "monthly": 10, "quarterly": 30, "annual": 270}


@dataclass(frozen=True)
class Series:
    id: str
    title: str
    units: str
    freq: str  # weekly | monthly | quarterly | annual
    source: str
    geo: str = "US"
    keywords: tuple[str, ...] = field(default_factory=tuple)
    # "rate" series are percentages, compared in percentage points.
    kind: str = "level"  # level | rate | index
    # Multiply raw values by this to get `units`.
    scale: float = 1.0
    lag: int | None = None  # overrides LAG_DAYS when set

    @property
    def lag_days(self) -> int:
        return self.lag if self.lag is not None else LAG_DAYS[self.freq]

    @property
    def url(self) -> str:
        return f"https://fred.stlouisfed.org/series/{self.id}"

    def describe(self) -> str:
        return f"{self.id}: {self.title} [{self.units}, {self.freq}, {self.geo}, source: {self.source}]"


NATIONAL: list[Series] = [
    Series("UNRATE", "Unemployment rate", "percent", "monthly", "BLS", kind="rate",
           keywords=("unemployment", "jobless", "unemployed")),
    Series("U6RATE", "U-6 unemployment rate, includes discouraged and part-time for economic reasons (the 'real' unemployment rate)",
           "percent", "monthly", "BLS", kind="rate", keywords=("real unemployment", "underemployment", "u-6", "discouraged")),
    Series("LNS14000006", "Unemployment rate, Black or African American", "percent", "monthly", "BLS", kind="rate",
           keywords=("black unemployment", "african american unemployment")),
    Series("LNS14000009", "Unemployment rate, Hispanic or Latino", "percent", "monthly", "BLS", kind="rate",
           keywords=("hispanic unemployment", "latino unemployment")),
    Series("LNS14000002", "Unemployment rate, women 16 and over", "percent", "monthly", "BLS", kind="rate",
           keywords=("women unemployment", "female unemployment")),
    Series("LNS14000001", "Unemployment rate, men 16 and over", "percent", "monthly", "BLS", kind="rate",
           keywords=("men unemployment", "male unemployment")),
    Series("LNS14000003", "Unemployment rate, White", "percent", "monthly", "BLS", kind="rate",
           keywords=("white unemployment",)),
    Series("CIVPART", "Labor force participation rate", "percent", "monthly", "BLS", kind="rate",
           keywords=("labor force participation", "workforce", "dropped out of the labor force")),
    Series("LNS13025703", "Share of unemployed who have been jobless 27 weeks or more (long-term unemployed)",
           "percent", "monthly", "BLS", kind="rate", keywords=("long-term unemployed",)),
    Series("UEMPMEAN", "Average (mean) duration of unemployment", "weeks", "monthly", "BLS",
           keywords=("weeks unemployed", "out of work for")),
    Series("PAYEMS", "Total nonfarm payroll jobs", "thousands of jobs", "monthly", "BLS",
           keywords=("jobs", "jobs created", "jobs lost", "payrolls", "employment")),
    Series("USPRIV", "Private sector payroll jobs", "thousands of jobs", "monthly", "BLS",
           keywords=("private sector jobs", "private-sector jobs", "private jobs")),
    Series("USGOVT", "Government payroll jobs (federal, state and local)", "thousands of jobs", "monthly", "BLS",
           keywords=("government jobs", "public sector jobs")),
    Series("CES9091000001", "Federal government payroll jobs", "thousands of jobs", "monthly", "BLS",
           keywords=("federal government jobs", "federal workers", "federal employees")),
    Series("MANEMP", "Manufacturing payroll jobs", "thousands of jobs", "monthly", "BLS",
           keywords=("manufacturing jobs", "factory jobs")),
    Series("CES0500000003", "Average hourly earnings, all private employees (nominal)", "dollars per hour", "monthly",
           "BLS", keywords=("wages", "hourly earnings", "pay")),
    Series("LES1252881600Q", "Median usual weekly real earnings, full-time workers (1982-84 dollars)",
           "1982-84 dollars per week", "quarterly", "BLS", keywords=("median wage", "real wages", "weekly earnings")),
    Series("MEHOINUSA672N", "Real median household income (inflation-adjusted dollars)", "dollars", "annual", "Census",
           keywords=("median household income", "middle class income", "family income")),
    Series("FEDMINNFRWG", "Federal minimum wage", "dollars per hour", "monthly", "U.S. Department of Labor", lag=0,
           keywords=("minimum wage",)),
    Series("CPIAUCSL", "Consumer Price Index, all items (seasonally adjusted)", "index 1982-84=100", "monthly", "BLS",
           kind="index", lag=16, keywords=("inflation", "prices", "cost of living", "cpi")),
    Series("CPILFESL", "Core CPI, excluding food and energy", "index 1982-84=100", "monthly", "BLS", kind="index", lag=16,
           keywords=("core inflation",)),
    Series("GASREGW", "Average price of regular gasoline, U.S.", "dollars per gallon", "weekly", "EIA",
           keywords=("gas prices", "gasoline", "price of gas", "gallon")),
    Series("GDPC1", "Real gross domestic product", "billions of 2017 dollars", "quarterly", "BEA",
           keywords=("gdp", "economy size", "economic output")),
    Series("A191RL1Q225SBEA", "Real GDP growth rate, quarterly (annualized)", "percent", "quarterly", "BEA",
           kind="rate", keywords=("gdp growth", "economic growth", "economy grew")),
    Series("A191RL1A225NBEA", "Real GDP growth rate, annual", "percent", "annual", "BEA", kind="rate",
           keywords=("annual gdp growth", "growth rate", "economic growth")),
    Series("GFDEBTN", "Total federal public debt", "dollars", "quarterly", "U.S. Treasury", scale=1e6,
           keywords=("national debt", "federal debt", "debt")),
    Series("FYFSD", "Federal budget surplus or deficit, fiscal year (negative = deficit)", "dollars", "annual",
           "U.S. Treasury", scale=1e6, keywords=("deficit", "budget deficit", "surplus")),
    Series("FYFSGDA188S", "Federal budget surplus or deficit as a share of GDP, fiscal year (negative = deficit)",
           "percent", "annual", "OMB / U.S. Treasury", kind="rate", keywords=("deficit as a share of the economy",)),
    Series("GFDEGDQ188S", "Total federal public debt as a share of GDP", "percent", "quarterly",
           "U.S. Treasury / BEA", kind="rate", keywords=("debt to gdp", "debt as a share of the economy")),
    Series("GDP", "Nominal gross domestic product (size of the economy, current dollars, annualized)", "dollars",
           "quarterly", "BEA", scale=1e9, keywords=("size of the economy", "gdp")),
    Series("UNEMPLOY", "Number of unemployed people", "thousands of people", "monthly", "BLS",
           keywords=("unemployed americans", "number of unemployed")),
    Series("LNS13000002", "Number of unemployed women 16 and over", "thousands of people", "monthly", "BLS",
           keywords=("unemployed women",)),
    Series("LNS13000001", "Number of unemployed men 16 and over", "thousands of people", "monthly", "BLS",
           keywords=("unemployed men",)),
    Series("POPTHM", "U.S. population", "people", "monthly", "Census", scale=1e3,
           keywords=("population", "americans", "people")),
    Series("PPAAUS00000A156NCEN", "Poverty rate, all ages", "percent", "annual", "Census (SAIPE)", kind="rate",
           keywords=("poverty", "poverty rate", "poor")),
]

STATES = {
    "AL": ("Alabama", "01"), "AK": ("Alaska", "02"), "AZ": ("Arizona", "04"), "AR": ("Arkansas", "05"),
    "CA": ("California", "06"), "CO": ("Colorado", "08"), "CT": ("Connecticut", "09"), "DE": ("Delaware", "10"),
    "DC": ("District of Columbia", "11"), "FL": ("Florida", "12"), "GA": ("Georgia", "13"), "HI": ("Hawaii", "15"),
    "ID": ("Idaho", "16"), "IL": ("Illinois", "17"), "IN": ("Indiana", "18"), "IA": ("Iowa", "19"),
    "KS": ("Kansas", "20"), "KY": ("Kentucky", "21"), "LA": ("Louisiana", "22"), "ME": ("Maine", "23"),
    "MD": ("Maryland", "24"), "MA": ("Massachusetts", "25"), "MI": ("Michigan", "26"), "MN": ("Minnesota", "27"),
    "MS": ("Mississippi", "28"), "MO": ("Missouri", "29"), "MT": ("Montana", "30"), "NE": ("Nebraska", "31"),
    "NV": ("Nevada", "32"), "NH": ("New Hampshire", "33"), "NJ": ("New Jersey", "34"), "NM": ("New Mexico", "35"),
    "NY": ("New York", "36"), "NC": ("North Carolina", "37"), "ND": ("North Dakota", "38"), "OH": ("Ohio", "39"),
    "OK": ("Oklahoma", "40"), "OR": ("Oregon", "41"), "PA": ("Pennsylvania", "42"), "RI": ("Rhode Island", "44"),
    "SC": ("South Carolina", "45"), "SD": ("South Dakota", "46"), "TN": ("Tennessee", "47"), "TX": ("Texas", "48"),
    "UT": ("Utah", "49"), "VT": ("Vermont", "50"), "VA": ("Virginia", "51"), "WA": ("Washington", "53"),
    "WV": ("West Virginia", "54"), "WI": ("Wisconsin", "55"), "WY": ("Wyoming", "56"),
}


# FRED doesn't use the short id for a few state series.
ID_OVERRIDES = {"ALMFG": "SMS01000003000000001"}


def state_id(template: str, code: str) -> str:
    sid = template.format(code=code)
    return ID_OVERRIDES.get(sid, sid)


def state_series(code: str) -> list[Series]:
    name, fips = STATES[code]
    out = [
        Series(f"{code}UR", f"{name} unemployment rate", "percent", "monthly", "BLS", geo=code, kind="rate", lag=24,
               keywords=("unemployment", "jobless")),
        Series(f"{code}NA", f"{name} total nonfarm payroll jobs", "thousands of jobs", "monthly", "BLS", geo=code, lag=24,
               keywords=("jobs", "jobs created", "jobs lost", "employment")),
        Series(state_id("{code}MFG", code), f"{name} manufacturing payroll jobs", "thousands of jobs", "monthly", "BLS", geo=code, lag=24,
               keywords=("manufacturing jobs", "factory jobs")),
        Series(f"{code}POP", f"{name} resident population", "people", "annual", "Census", geo=code, scale=1e3,
               keywords=("population", "residents")),
        Series(f"PPAA{code}{fips}000A156NCEN", f"{name} poverty rate, all ages", "percent", "annual",
               "Census (SAIPE)", geo=code, kind="rate", keywords=("poverty", "poverty rate")),
    ]
    if code == "DC":  # BLS publishes no DC manufacturing series
        out = [s for s in out if "manufacturing" not in s.title]
    return out


def all_series() -> list[Series]:
    out = list(NATIONAL)
    for code in STATES:
        out.extend(state_series(code))
    return out


_BY_ID = {s.id: s for s in all_series()}


def get(series_id: str) -> Series:
    try:
        return _BY_ID[series_id]
    except KeyError as e:
        raise KeyError(f"{series_id} is not in the approved catalog") from e


# Groups of state series, used for "rank among states" questions.
STATE_TEMPLATES = {
    "unemployment rate": "{code}UR",
    "nonfarm jobs": "{code}NA",
    "manufacturing jobs": "{code}MFG",
    "population": "{code}POP",
}
