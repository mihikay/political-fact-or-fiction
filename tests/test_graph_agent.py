"""The agent graph, driven by a scripted stand-in for the model (no API calls)."""

from langchain_core.messages import AIMessage

from factcheck import graph_agent as g


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, _messages):
        return self.replies.pop(0)


def call(name, args, i):
    return {"name": name, "args": args, "id": f"c{i}", "type": "tool_call"}


STREAK = {"operation": "streak", "series_id": "UNRATE", "claimed_value": 36, "direction": "above",
          "threshold": 8.0}


def _run(planner_msgs, reviews):
    rev = Scripted([{"raw": AIMessage(content=""), "parsed": r} for r in reviews])
    app, _ = g.build("claude-haiku-5-5", planner=Scripted(planner_msgs), reviewer=rev)
    return g.check_claim(app, "Unemployment has been above 8% for 36 straight months.", "2012-02-14")


def test_replans_after_a_bad_series_then_verdict_comes_from_the_check():
    v, log = _run([
        AIMessage(content="", tool_calls=[call("run_check", {**STREAK, "series_id": "MADE_UP"}, 1)]),
        AIMessage(content="", tool_calls=[call("run_check", STREAK, 2)]),
        AIMessage(content="", tool_calls=[call("submit_verdict", {"checkable": True, "reason": "streak",
                                                                    "check_numbers": [2]}, 3)]),
    ], [g.Review(approve=True, problem="")])
    assert v.rating == "accurate" and len(v.results) == 1
    assert any("reviewer: approved" in s for s in log)


def test_reviewer_can_send_work_back_once():
    v, log = _run([
        AIMessage(content="", tool_calls=[call("run_check", {**STREAK, "claimed_value": 10}, 1)]),
        AIMessage(content="", tool_calls=[call("submit_verdict", {"checkable": True, "reason": "x",
                                                                    "check_numbers": [1]}, 2)]),
        AIMessage(content="", tool_calls=[call("run_check", STREAK, 3)]),
        AIMessage(content="", tool_calls=[call("submit_verdict", {"checkable": True, "reason": "x",
                                                                    "check_numbers": [2]}, 4)]),
    ], [g.Review(approve=False, problem="wrong number"), g.Review(approve=True, problem="")])
    assert v.rating == "accurate"
    assert any("sent back" in s for s in log)


def test_no_verdict_means_cannot_verify():
    v, _ = _run([AIMessage(content="I think it's true.")], [])
    assert v.rating == "cannot_verify"
