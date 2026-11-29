"""Build the evaluation set from LIAR2.

Picks statements that contain a number AND a topic our data can speak to
(jobs, unemployment, prices, wages, debt, GDP, poverty, population...).
Nothing is trained here, so every LIAR2 split is fair game for testing, as
long as prompt tuning never sees the test claims:
  - dev set (40 claims from train): the only claims looked at while writing prompts
  - test set: every candidate from LIAR2's valid+test splits, plus 260 more
    sampled from train (none overlapping the dev set)

The `checkable_hand_tag` column (can this claim's key number be tested with
our data series?) was filled in by hand and is kept when this script re-runs.

Download first (about 24 MB):
  for f in train valid test; do
    curl -sL -o data/raw/liar2/$f.csv https://raw.githubusercontent.com/chengxuphd/liar2/main/liar2/$f.csv
  done
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "liar2"

LABELS = {0: "pants-fire", 1: "false", 2: "barely-true", 3: "half-true", 4: "mostly-true", 5: "true"}
# Three buckets, the usual way to collapse PolitiFact's six-point scale.
BUCKET = {0: "false", 1: "false", 2: "mixed", 3: "mixed", 4: "true", 5: "true"}

NUMBER = r"\d|percent|million|billion|trillion|\bhalf\b|double|triple|record|lowest|highest"
TOPIC = (r"unemploy|jobless|\bjobs?\b|payroll|labor force|work ?force|inflation|consumer price|\bcpi\b|"
         r"gas prices?|price of gas|gallon of gas|\bwages?\b|median (?:household )?income|earnings|"
         r"national debt|federal debt|\bdeficit\b|\bgdp\b|economic growth|economy grew|"
         r"poverty|population|minimum wage|manufacturing")


def load(split: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / f"{split}.csv")
    d["split"] = split
    return d


def candidates(d: pd.DataFrame) -> pd.DataFrame:
    s = d.statement.str.lower()
    m = s.str.contains(NUMBER, regex=True) & s.str.contains(TOPIC, regex=True)
    out = d[m].copy()
    out["date_iso"] = pd.to_datetime(out.date).dt.strftime("%Y-%m-%d")
    out["label_name"] = out.label.map(LABELS)
    out["bucket"] = out.label.map(BUCKET)
    cols = ["id", "split", "date_iso", "speaker", "state_info", "context", "statement",
            "label", "label_name", "bucket", "justification"]
    return out[cols]


if __name__ == "__main__":
    train = candidates(load("train"))
    dev = train.sample(40, random_state=42)
    extra = train[~train.id.isin(dev.id)].sample(260, random_state=7)
    test = pd.concat([candidates(pd.concat([load("valid"), load("test")])), extra], ignore_index=True)
    old = ROOT / "eval" / "test_set.csv"
    tags = pd.read_csv(old).set_index("id").checkable_hand_tag if old.exists() else None
    test.insert(10, "checkable_hand_tag", test.id.map(tags) if tags is not None else None)
    test.to_csv(old, index=False)
    dev.to_csv(ROOT / "eval" / "dev_set.csv", index=False)
    print(f"test: {len(test)} claims; dev: {len(dev)} claims")
    print(test.bucket.value_counts().to_dict())
