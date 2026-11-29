"""Draw the results chart for the README from the saved, re-scored results."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TO = {"accurate": "true", "close": "mixed", "inaccurate": "false"}
MODELS = [("claude-opus-5-5", "Opus 5.5", "#257de0"), ("claude-haiku-5-5", "Haiku 5.5", "#f47230")]


def stats(model):
    r = pd.read_json(ROOT / f"eval/results/test_claude_{model}_rescored.jsonl", lines=True)
    a = r[r.rating != "cannot_verify"].copy()
    a["pred"] = a.rating.map(TO)
    tagged = r[r.checkable_hand_tag]
    b = a[(a.pred != "mixed") & (a.bucket != "mixed")]
    return {
        "Checkable claims answered": 100 * (tagged.rating != "cannot_verify").mean(),
        "True vs false: matched PolitiFact": 100 * (b.pred == b.bucket).mean(),
        "Said \"Accurate\" on a false claim": 100 * ((a.pred == "true") & (a.bucket == "false")).sum() / (a.pred == "true").sum(),
        "Cost for all 507 claims": r.cost_usd.sum(),
    }


S = {m: stats(m) for m, _, _ in MODELS}
panels = list(S[MODELS[0][0]].keys())
notes = ["higher is better", "higher is better", "lower is better", "lower is better"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
fig.patch.set_facecolor("white")
for ax, title, note in zip(axes, panels, notes):
    vals = [S[m][title] for m, _, _ in MODELS]
    labels = [n for _, n, _ in MODELS]
    colors = [c for _, _, c in MODELS]
    ax.bar(labels, vals, color=colors, width=0.55)
    is_cost = title.startswith("Cost")
    for i, v in enumerate(vals):
        ax.text(i, v, f"${v:.2f}" if is_cost else f"{v:.0f}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color="#191919")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#191919", loc="left", pad=20)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=9.5, color="#666666", va="bottom")
    ax.set_ylim(0, max(vals) * 1.25 if is_cost else (100 if max(vals) > 30 else 30))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.set_yticks([])
    ax.tick_params(axis="x", colors="#191919", length=0)
fig.suptitle("Fact-checking 507 real political claims against government data", x=0.01, ha="left",
             fontsize=14, fontweight="bold", color="#191919")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(ROOT / "docs/results.png", dpi=200)
print({m: {k: round(v, 2) for k, v in s.items()} for m, s in S.items()})
