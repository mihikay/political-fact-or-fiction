"""Re-run only the Python math on a saved results file, with no model calls.

The model's plans (which series, dates and numbers to check) are saved per claim, so a fix
to the math layer can be re-scored for free:

    python scripts/rescore.py eval/results/test_claude_claude-opus-5-5.jsonl

Writes <name>_rescored.jsonl next to the input and prints the scores. Plans are not changed.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factcheck.agent import Verdict  # noqa: E402
from factcheck.checks import Check, combine, run  # noqa: E402
from run_eval import score  # noqa: E402


def rescore(path: Path) -> Path:
    out = path.with_name(path.stem + "_rescored.jsonl")
    with path.open() as f, out.open("w") as g:
        for line in f:
            rec = json.loads(line)
            if rec["rating"] != "cannot_verify" or rec.get("checks"):
                date = str(rec["date"])[:10]
                results = [run(Check(**c), as_of=date) for c in rec["checks"]]
                v = Verdict(rec["statement"], date, combine(results), rec["reason"], results)
                rec.update({k: val for k, val in v.to_dict().items() if k not in ("claim", "error")})
            g.write(json.dumps(rec) + "\n")
    return out


if __name__ == "__main__":
    out = rescore(Path(sys.argv[1]))
    print(json.dumps(score(out), indent=2, default=str))
