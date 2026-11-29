"""Run the LangGraph agent on the evaluation set, in the same format as run_eval.py.

    python scripts/run_agent_eval.py --model claude-haiku-5-5 --set test --max-cost 0.60
    python scripts/run_agent_eval.py --model claude-opus-5-5 --sample 60 --max-cost 1.00

Each line of the results file also keeps the agent's step log.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factcheck import graph_agent  # noqa: E402
from run_eval import score  # noqa: E402


def sample_ids(df: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Half hand-tagged checkable, half not, so both skills get tested."""
    a = df[df.checkable_hand_tag].sample(n=min(n // 2, int(df.checkable_hand_tag.sum())), random_state=seed)
    b = df[~df.checkable_hand_tag].sample(n=n - len(a), random_state=seed)
    return pd.concat([a, b]).sort_index()


def run(args) -> Path:
    df = pd.read_csv(ROOT / "eval" / f"{args.set}_set.csv")
    if args.sample:
        df = sample_ids(df, args.sample)
    if args.limit:
        df = df.head(args.limit)
    app, spend = graph_agent.build(args.model)
    name = args.name or f"{args.set}_agent_{args.model}" + (f"_sample{args.sample}" if args.sample else "")
    out = ROOT / "eval" / "results" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    with out.open("a") as f:
        for row in df.itertuples():
            if row.id in done:
                continue
            if args.max_cost and spend.cost_usd >= args.max_cost:
                print(f"Stopping: spent ${spend.cost_usd:.2f}, budget is ${args.max_cost:.2f}")
                break
            c0, t0 = spend.cost_usd, time.time()
            v, log = graph_agent.check_claim(app, row.statement, row.date_iso, speaker=row.speaker,
                                             context=row.context if isinstance(row.context, str) else "")
            rec = {"id": row.id, "statement": row.statement, "date": row.date_iso, "speaker": row.speaker,
                   "politifact": row.label_name, "bucket": row.bucket,
                   "checkable_hand_tag": bool(getattr(row, "checkable_hand_tag", False)),
                   **v.to_dict(), "cost_usd": spend.cost_usd - c0, "seconds": round(time.time() - t0, 2),
                   "steps": sum(1 for s in log if s.startswith("planner")), "log": log}
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"{rec['label']:<16} PF={row.label_name:<11} steps={rec['steps']} ${rec['cost_usd']:.4f}  {row.statement[:60]}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--set", default="test", choices=["test", "dev"])
    p.add_argument("--sample", type=int, help="balanced sample of N claims (half checkable)")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-cost", type=float, default=0.0)
    p.add_argument("--name")
    a = p.parse_args()
    path = run(a)
    print(json.dumps(score(path), indent=2, default=str))
