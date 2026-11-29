"""Command line:

  python -m factcheck claim "Unemployment has been above 8 percent for 36 straight months" --date 2012-02-14
  python -m factcheck speech https://www.presidency.ucsb.edu/documents/... --out report.md

Add --backend ollama to use a free local model instead of Claude.
Add --agent (claim only) to use the LangGraph agent and print its steps.
"""

import argparse
import json
import sys

from . import llm as llm_mod
from .agent import LABELS, check_claim, check_speech


def main(argv=None):
    p = argparse.ArgumentParser(prog="factcheck")
    p.add_argument("--backend", choices=["claude", "ollama"], default="claude")
    p.add_argument("--model")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("claim", help="check one claim")
    c.add_argument("text")
    c.add_argument("--date", required=True, help="YYYY-MM-DD the claim was made")
    c.add_argument("--speaker", default="unknown")
    c.add_argument("--json", action="store_true")
    c.add_argument("--agent", action="store_true", help="use the LangGraph agent (Claude only) and show its steps")
    s = sub.add_parser("speech", help="pull out and check every numeric claim in a transcript")
    s.add_argument("url", help="American Presidency Project link")
    s.add_argument("--out", help="write a Markdown report here")
    a = p.parse_args(argv)

    if a.cmd == "claim" and a.agent:
        from . import graph_agent
        app, spend = graph_agent.build(a.model or "claude-opus-5-5")
        v, log = graph_agent.check_claim(app, a.text, a.date, a.speaker)
        print("\n".join(log) + f"\n(cost ${spend.cost_usd:.4f})\n")
        print(f"{LABELS[v.rating]}\n{v.explanation()}")
        return
    model = llm_mod.make(a.backend, a.model)
    if a.cmd == "claim":
        v = check_claim(model, a.text, a.date, a.speaker)
        if a.json:
            print(json.dumps(v.to_dict(), indent=2))
        else:
            print(f"{LABELS[v.rating]}\n{v.explanation()}")
            for src in v.sources():
                print(f"  source: {src}")
    else:
        from .presidency import fetch
        sp = fetch(a.url)
        rows = check_speech(model, sp.text, sp.date, sp.speaker)
        lines = [f"# Fact-check: {sp.title}", f"{sp.speaker}, {sp.date} · [transcript]({sp.url})", ""]
        counts = {}
        for claim, v in rows:
            counts[v.rating] = counts.get(v.rating, 0) + 1
            lines += [f"## {LABELS[v.rating]}", f"> {claim.quote}", "", v.explanation(), ""]
            lines += [f"- Source: {src}" for src in v.sources()] + [""]
        summary = ", ".join(f"{LABELS[k]}: {n}" for k, n in counts.items())
        lines.insert(2, f"**{len(rows)} numeric claims.** {summary}  ")
        lines.insert(3, f"Model cost: ${model.usage.cost_usd:.3f} over {model.usage.calls} calls")
        report = "\n".join(lines)
        if a.out:
            open(a.out, "w").write(report)
            print(f"Wrote {a.out}")
        else:
            print(report)


if __name__ == "__main__":
    sys.exit(main())
