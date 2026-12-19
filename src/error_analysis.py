"""
error_analysis.py

Error analysis on misclassified test examples, in two steps.

1. Draw a random sample and write it to a CSV with an empty `cause` column:
       python src/error_analysis.py sample --run transformer_imdb
2. Read each text, fill in `cause` (see CAUSES) and an optional `note`, then:
       python src/error_analysis.py report --run transformer_imdb

Causes are assigned by reading, not by keyword rules: sarcasm and missing
context cannot be detected reliably by a regex.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from evaluate import RESULTS_DIR

CAUSES = {
    "negation": "Polarity is flipped by a negation (not, can't, never)",
    "sarcasm": "The literal words say the opposite of what is meant",
    "mixed": "Positive and negative content in the same text",
    "no_signal": "Nothing in the text reveals the label (neutral, or context is missing)",
    "missed_cue": "A clear sentiment word or phrase is present, but the model missed or underweighted it",
    "truncated": "The verdict comes after the 256 tokens DistilBERT reads",
    "label_noise": "The gold label looks wrong to a human reader",
    "language": "Not (mainly) English",
}


def sample_errors(run: str, n: int = 30, seed: int = 42, results_dir: str = RESULTS_DIR) -> str:
    out = os.path.join(results_dir, f"errors_{run}.csv")
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; delete it first if you want to lose its annotations")
    wrong = pd.read_csv(os.path.join(results_dir, f"misclassified_{run}.csv"))
    sample = wrong.sample(n=min(n, len(wrong)), random_state=seed).assign(cause="", note="")
    sample.to_csv(out, index=False)
    return out


def report(run: str, results_dir: str = RESULTS_DIR) -> str:
    df = pd.read_csv(os.path.join(results_dir, f"errors_{run}.csv"), keep_default_na=False)
    unknown = set(df["cause"]) - set(CAUSES)
    if unknown:
        raise ValueError(f"Missing or unknown cause(s) {sorted(unknown)}; use one of {sorted(CAUSES)}")
    cell = lambda t: str(t).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = [f"# Error analysis: {run}", "", f"{len(df)} misclassified test examples, sampled at random.", "",
             "| Cause | Count | What it means | Example |", "|---|---|---|---|"]
    for cause, count in df["cause"].value_counts().items():
        row = df[df["cause"] == cause].iloc[0]
        text = row["text"] if len(row["text"]) <= 160 else row["text"][:157] + "..."
        gold = "positive" if row["label"] == 1 else "negative"
        note = f"; {cell(row['note'])}" if row["note"] else ""
        lines.append(f"| {cause} | {count} | {CAUSES[cause]} | \"{cell(text)}\" (gold: {gold}{note}) |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(results_dir, f"errors_{run}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "report"])
    parser.add_argument("--run", required=True, help="e.g. baseline_twitter, transformer_imdb")
    parser.add_argument("-n", type=int, default=30)
    args = parser.parse_args()
    print(sample_errors(args.run, n=args.n) if args.step == "sample" else report(args.run))
