"""Step 2: look at the data before training anything.

Writes results/data_overview.csv (size of each model's code) and
results/top_tokens_by_model.csv (the tokens each model uses most, relative to the others).
"""
import re
from collections import Counter

import pandas as pd

from jsattr.config import RESULTS_DIR
from jsattr.data import load

TOKEN = re.compile(r"\b\w+\b")


def main():
    df = load()
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Basic counts: are the classes balanced? How long is the code?
    print(f"{len(df):,} programs, {df.model_name.nunique()} models, {df.task_id.nunique()} tasks")
    print("Programs per (model, task):", df.groupby(["model_name", "task_id"]).size().value_counts().to_dict())

    df["lines"] = df.js_original.str.count("\n") + 1
    df["comment_lines"] = df.js_original.str.count(r"(?m)^\s*(//|/\*|\*)")
    df["uses_arrow_fn"] = df.js_original.str.contains("=>")
    df["uses_semicolons_ratio"] = df.js_original.str.count(";") / df["lines"]
    overview = df.groupby("model_name").agg(
        programs=("task_id", "size"),
        median_lines=("lines", "median"),
        median_tokens=("js_original_tokens", "median"),
        median_comment_lines=("comment_lines", "median"),
        semicolons_per_line=("uses_semicolons_ratio", "median"),
    ).round(2).sort_values("median_lines")
    overview.to_csv(RESULTS_DIR / "data_overview.csv")
    print(overview.to_string())

    # 2. Share of programs longer than 512 tokens: the transformer models only see the first 512.
    over = (df.js_original_tokens > 512).mean()
    print(f"\nPrograms longer than 512 tokens (truncated by BERT/CodeT5): {over:.0%}")

    # 3. Which tokens are "typical" of each model? Ratio of the model's rate to the overall rate.
    total = Counter()
    per_model = {}
    for m, g in df.groupby("model_name"):
        c = Counter(t for code in g.js_original for t in TOKEN.findall(code))
        per_model[m] = c
        total.update(c)
    n_total = sum(total.values())
    rows = []
    for m, c in per_model.items():
        n = sum(c.values())
        scored = [(t, (c[t] / n) / (total[t] / n_total)) for t in c if total[t] >= 500]
        for t, lift in sorted(scored, key=lambda x: -x[1])[:15]:
            rows.append({"model_name": m, "token": t, "lift": round(lift, 2), "count": c[t]})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "top_tokens_by_model.csv", index=False)
    print("\nWrote results/data_overview.csv and results/top_tokens_by_model.csv")


if __name__ == "__main__":
    main()
