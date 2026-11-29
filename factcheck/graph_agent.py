"""The agentic version of the fact-checker, built as a LangGraph graph.

                ┌─────────────┐   tool calls   ┌─────────┐
     claim ───> │   planner   │ ─────────────> │  tools  │
                │   (model)   │ <───────────── │ (Python)│
                └─────────────┘  tool results  └─────────┘
                       │ submit_verdict
                       v
                ┌─────────────┐   problem found (once)
                │  reviewer   │ ──────────────────────> back to planner
                │   (model)   │
                └─────────────┘
                       │ approved
                       v
                    verdict

The planner chooses its own tools: search the catalog, look at the data, run one of the
8 deterministic checks, and finally submit a verdict. A failed lookup or check goes back
to it as an error message, so it can re-plan. A separate reviewer reads the claim, the
checks and the evidence and can send the work back once.

The same safety rules as the single-pass pipeline hold: the model never does math and
never sets the final rating. The rating comes from `combine()` over the checks it chose.
"""

from __future__ import annotations

import json
import os
import time
from typing import Annotated, Literal, Optional, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from . import catalog, fred
from .agent import PLAN_SYSTEM, Verdict, _plan_user
from .checks import Check, Result, combine, run
from .llm import CACHE_WRITE_MULT, PRICES

MAX_STEPS = 8          # planner turns per claim
MAX_REVIEWS = 2        # the reviewer can send work back once

# ---------------------------------------------------------------- tools
# The tool functions below only define the schema the model sees. They run inside
# `tools_node`, which also knows the claim date and keeps the check results.


@tool
def search_series(query: str) -> str:
    """Find approved data series whose name matches a few keywords, e.g. 'women unemployment'."""
    return ""


@tool
def get_data(series_id: str, start: str, end: Optional[str] = None) -> str:
    """Look at a series' values from start (YYYY-MM-DD) to end, as they were available on the
    claim date. Use this to see the data before choosing a check. Returns at most 24 points."""
    return ""


@tool(args_schema=Check)
def run_check(**kwargs) -> str:
    """Run one numeric check on official data. Returns the computed value, the evidence and
    how well it matches the claim. Each call gets a check number you can cite in submit_verdict."""
    return ""


@tool
def submit_verdict(checkable: bool, reason: str, check_numbers: list[int]) -> str:
    """Finish. checkable=false if the claim's key numbers can't be tested with the approved
    data. Otherwise list the check numbers (from run_check) that test the claim's key numbers.
    The final rating is computed from those checks, not chosen by you."""
    return ""


TOOLS = [search_series, get_data, run_check, submit_verdict]

AGENT_SYSTEM = PLAN_SYSTEM + """

HOW TO WORK (you are now an agent with tools):
1. If you're unsure which series fits, use search_series. If you're unsure about dates or units, \
use get_data to look at the data first.
2. Use run_check for each key number. If a check fails or the result looks like the wrong \
series, dates or units, fix it and run it again. Only cite checks that test what the speaker meant.
3. Always end by calling submit_verdict, and call it alone. Never compute anything yourself."""


class Review(BaseModel):
    approve: bool = Field(description="True if the checks fairly test what the speaker claimed")
    problem: str = Field(description="If not approved: what is wrong and how to fix it, in one or two sentences. Else empty.")


REVIEW_SYSTEM = """You review a fact-check before it is published. You get the claim, its date, \
and the checks that were run on official data, with their evidence. Approve unless there is a \
clear problem: the wrong series for what the speaker meant, the wrong time period, the wrong \
units or sign, a check that tests a different number than the speaker said, or a claim that \
should have been "can't verify" (a forecast, a budget, a city, a poll, or mainly about blame). \
Do not judge whether the claim is true; the checks do that. Do not ask for more precision \
than the speaker used."""


# ---------------------------------------------------------------- state


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    claim: str
    date: str
    results: list[Result]
    submitted: Optional[dict]
    reviews: int
    steps: int
    log: list[str]


class Spend:
    """Token cost across one run, priced like llm.Usage."""

    def __init__(self, model: str):
        self.model = model
        self.cost_usd = 0.0
        self.calls = 0

    def add(self, msg: AIMessage) -> None:
        u = msg.usage_metadata or {}
        d = u.get("input_token_details", {}) or {}
        read, write = d.get("cache_read", 0) or 0, d.get("cache_creation", 0) or 0
        fresh = u.get("input_tokens", 0) - read - write
        p = PRICES[self.model]
        self.cost_usd += (fresh * p[0] + write * p[0] * CACHE_WRITE_MULT + u.get("output_tokens", 0) * p[1]
                          + read * p[2]) / 1e6
        self.calls += 1


def _chat(model: str) -> ChatAnthropic:
    key = os.environ.get("FACTCHECK_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    return ChatAnthropic(model=model, api_key=key, anthropic_api_url="https://api.anthropic.com",
                         max_tokens=8000, output_config={"effort": "medium"}, max_retries=3)


def _short(r: Result) -> str:
    if r.rating == "cannot_verify":
        return f"could not run: {r.detail}"
    return "; ".join(r.evidence) + f" → {r.rating}"


# ---------------------------------------------------------------- graph


def build(model: str = "claude-haiku-5-5", spend: Optional[Spend] = None, planner=None, reviewer=None):
    """planner/reviewer can be swapped for scripted stand-ins in tests."""
    spend = spend or Spend(model)
    planner = planner or _chat(model).bind_tools(TOOLS)
    reviewer = reviewer or _chat(model).with_structured_output(Review, method="json_schema", include_raw=True)
    system = SystemMessage(content=[{"type": "text", "text": AGENT_SYSTEM, "cache_control": {"type": "ephemeral"}}])

    def plan_node(state: State) -> dict:
        msg = planner.invoke([system] + state["messages"])
        spend.add(msg)
        names = [c["name"] for c in msg.tool_calls]
        return {"messages": [msg], "steps": state["steps"] + 1,
                "log": state["log"] + [f"planner -> {', '.join(names) or 'no tool call'}"]}

    def tools_node(state: State) -> dict:
        last = state["messages"][-1]
        results = list(state["results"])
        out, log, submitted = [], list(state["log"]), None
        for call in last.tool_calls:
            name, args = call["name"], call["args"]
            try:
                if name == "search_series":
                    words = args["query"].lower().split()
                    hits = [s for s in catalog.all_series() if all(w in s.describe().lower() for w in words)]
                    text = "\n".join(s.describe() for s in hits[:15]) or "No match. Try fewer or different words."
                elif name == "get_data":
                    s = fred.available_as_of(args["series_id"], state["date"])
                    s = s[s.index >= fred._to_ts(args["start"])]
                    if args.get("end"):
                        s = s[s.index <= fred._to_ts(args["end"])]
                    if len(s) > 24:
                        s = s.iloc[:: max(1, len(s) // 24)]
                    text = "\n".join(f"{i:%Y-%m}: {v:g}" for i, v in s.items()) or "No data in that range."
                elif name == "run_check":
                    r = run(Check(**args), as_of=state["date"])
                    results.append(r)
                    text = f"check #{len(results)}: {_short(r)}"
                elif name == "submit_verdict":
                    submitted = args
                    text = "Submitted for review."
                else:
                    text = f"Unknown tool {name}"
            except Exception as e:  # bad ids, bad dates, bad schema: tell the planner and let it re-plan
                text = f"Error: {type(e).__name__}: {str(e)[:200]}"
            out.append(ToolMessage(content=text, tool_call_id=call["id"]))
            log.append(f"  {name}({json.dumps(args)[:120]}) -> {text.splitlines()[0][:120]}")
        return {"messages": out, "results": results, "submitted": submitted, "log": log}

    def review_node(state: State) -> dict:
        sub = state["submitted"]
        chosen = [state["results"][i - 1] for i in sub.get("check_numbers", []) if 0 < i <= len(state["results"])]
        if not sub.get("checkable") or not chosen:
            return {"reviews": state["reviews"] + 1, "log": state["log"] + ["reviewer: skipped (can't verify)"]}
        body = (f"Claim: {state['claim']}\nDate: {state['date']}\nProposed reason: {sub.get('reason')}\n\nChecks:\n"
                + "\n".join(f"- {r.check.model_dump(exclude_none=True)}\n  evidence: {_short(r)}" for r in chosen))
        out = reviewer.invoke([SystemMessage(content=REVIEW_SYSTEM), HumanMessage(content=body)])
        spend.add(out["raw"])
        rev: Review = out["parsed"] or Review(approve=True, problem="")
        log = state["log"] + [f"reviewer: {'approved' if rev.approve else 'sent back: ' + rev.problem[:150]}"]
        if rev.approve or state["reviews"] + 1 >= MAX_REVIEWS:
            return {"reviews": state["reviews"] + 1, "log": log}
        return {"reviews": state["reviews"] + 1, "submitted": None, "log": log,
                "messages": [HumanMessage(content=f"A reviewer found a problem: {rev.problem} "
                                                  "Fix it with new checks if you can, then call submit_verdict again.")]}

    def after_plan(state: State) -> Literal["tools", "end"]:
        last = state["messages"][-1]
        if last.tool_calls and state["steps"] <= MAX_STEPS:
            return "tools"
        return "end"

    def after_tools(state: State) -> Literal["review", "plan", "end"]:
        if state["submitted"]:
            return "review"
        return "plan" if state["steps"] < MAX_STEPS else "end"

    def after_review(state: State) -> Literal["plan", "end"]:
        return "end" if state["submitted"] else "plan"

    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("tools", tools_node)
    g.add_node("review", review_node)
    g.set_entry_point("plan")
    g.add_conditional_edges("plan", after_plan, {"tools": "tools", "end": END})
    g.add_conditional_edges("tools", after_tools, {"review": "review", "plan": "plan", "end": END})
    g.add_conditional_edges("review", after_review, {"plan": "plan", "end": END})
    return g.compile(), spend


def check_claim(app, claim: str, when: str, speaker: str = "unknown", context: str = "") -> tuple[Verdict, list[str]]:
    """Run the graph on one claim. Returns the verdict and a readable step log."""
    state: State = {"messages": [HumanMessage(content=_plan_user(claim, speaker, when, context))],
                    "claim": claim, "date": when, "results": [], "submitted": None,
                    "reviews": 0, "steps": 0, "log": []}
    try:
        final = app.invoke(state, {"recursion_limit": 4 * MAX_STEPS + 10})
    except Exception as e:  # API errors, refusals: never guess
        return Verdict(claim, when, "cannot_verify", "The agent stopped with an error.", error=str(e)[:200]), []
    sub = final.get("submitted")
    if not sub:
        return (Verdict(claim, when, "cannot_verify", "The agent ran out of steps without a verdict."),
                final["log"])
    chosen = [final["results"][i - 1] for i in sub.get("check_numbers", []) if 0 < i <= len(final["results"])]
    if not sub.get("checkable") or not chosen:
        return Verdict(claim, when, "cannot_verify", sub.get("reason", "")), final["log"]
    return Verdict(claim, when, combine(chosen), sub.get("reason", ""), chosen), final["log"]
