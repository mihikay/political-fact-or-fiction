"""Run the fact-checker on the labeled evaluation set and score it.

    python scripts/run_eval.py --backend claude --set test
    python scripts/run_eval.py --backend ollama --model qwen2.5:7b-instruct --set test

Results are saved one line per claim, so an interrupted run picks up where it stopped.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factcheck import llm as llm_mod  # noqa: E402
from factcheck.agent import check_claim  # noqa: E402

# Our rating -> PolitiFact bucket
TO_BUCKET = {"accurate": "true", "close": "mixed", "inaccurate": "false"}


def run(args) -> Path:
    df = pd.read_csv(ROOT / "eval" / f"{args.set}_set.csv")
    if args.limit:
        df = df.head(args.limit)
    model = llm_mod.make(args.backend, args.model)
    name = args.name or f"{args.set}_{args.backend}_{model.model.replace(':', '-')}"
    out = ROOT / "eval" / "results" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    with out.open("a") as f:
        for row in df.itertuples():
            if row.id in done:
                continue
            if args.max_cost and model.usage.cost_usd >= args.max_cost:
                print(f"Stopping: spent ${model.usage.cost_usd:.2f}, budget is ${args.max_cost:.2f}")
                break
            u0 = (model.usage.cost_usd, model.usage.input_tokens, model.usage.output_tokens, model.usage.seconds)
            t0 = time.time()
            v = check_claim(model, row.statement, row.date_iso, speaker=row.speaker,
                            context=row.context if isinstance(row.context, str) else "")
            rec = {"id": row.id, "statement": row.statement, "date": row.date_iso, "speaker": row.speaker,
                   "politifact": row.label_name, "bucket": row.bucket,
                   "checkable_hand_tag": bool(getattr(row, "checkable_hand_tag", False)),
                   **v.to_dict(),
                   "cost_usd": model.usage.cost_usd - u0[0],
                   "input_tokens": model.usage.input_tokens - u0[1],
                   "output_tokens": model.usage.output_tokens - u0[2],
                   "seconds": round(time.time() - t0, 2)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{rec['label']:<16} PF={row.label_name:<11} {row.statement[:80]}")
    return out


def score(path: Path) -> dict:
    r = pd.read_json(path, lines=True)
    ans = r[r.rating != "cannot_verify"].copy()
    ans["pred"] = ans.rating.map(TO_BUCKET)
    tagged = r[r.checkable_hand_tag]
    untagged = r[~r.checkable_hand_tag]
    s = {
        "claims": len(r),
        "answered": len(ans),
        "coverage_on_checkable": float((tagged.rating != "cannot_verify").mean()) if len(tagged) else None,
        "answered_when_not_checkable": float((untagged.rating != "cannot_verify").mean()) if len(untagged) else None,
        "accuracy_3way": float((ans.pred == ans.bucket).mean()) if len(ans) else None,
        # The errors that matter most: calling a False claim accurate, or a True claim inaccurate.
        "serious_errors": int(((ans.pred == "true") & (ans.bucket == "false")).sum()
                              + ((ans.pred == "false") & (ans.bucket == "true")).sum()),
        "majority_baseline_3way": float(ans.bucket.value_counts(normalize=True).max()) if len(ans) else None,
        "cost_total_usd": float(r.cost_usd.sum()),
        "cost_per_claim_usd": float(r.cost_usd.mean()),
        "seconds_per_claim": float(r.seconds.mean()),
        "errors": int(r.error.notna().sum()),
    }
    # binary: true-ish vs false-ish, ignoring the middle ratings
    b = ans[(ans.pred != "mixed") & (ans.bucket != "mixed")]
    s["accuracy_true_vs_false"] = float((b.pred == b.bucket).mean()) if len(b) else None
    s["n_true_vs_false"] = len(b)
    s["confusion"] = pd.crosstab(ans.bucket, ans.pred).to_dict() if len(ans) else {}
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["claude", "ollama"], default="claude")
    p.add_argument("--model")
    p.add_argument("--max-cost", type=float, default=0.0,
                   help="stop this run once its API spend reaches this many USD (0 = no cap)")
    p.add_argument("--set", default="test", choices=["test", "dev"])
    p.add_argument("--limit", type=int)
    p.add_argument("--name")
    p.add_argument("--score-only", type=Path)
    a = p.parse_args()
    path = a.score_only or run(a)
    print(json.dumps(score(path), indent=2))
