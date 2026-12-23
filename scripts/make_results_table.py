"""Step 4b: turn results/baselines.csv into a Markdown table (paper vs. our two splits)."""
import pandas as pd

from jsattr.config import RESULTS_DIR

ORDER = ["XGBoost", "Random Forest", "Linear SVM", "Logistic Regression", "KNN"]
NAMES = {"gpt5": "5-class (GPT)", "ten": "10-class", "twenty": "20-class"}


def main():
    df = pd.read_csv(RESULTS_DIR / "baselines.csv")
    out = []
    for variant, g in df.groupby("variant", sort=False):
        out.append(f"\n**{variant}** (accuracy %: paper / ours random split / ours split by task)\n")
        header = "| Classifier | " + " | ".join(NAMES[c] for c in NAMES if c in set(g.classes)) + " |"
        out += [header, "|---" * (header.count("|") - 1) + "|"]
        for clf in ORDER:
            cells = []
            for c in NAMES:
                s = g[(g.classes == c) & (g.classifier == clf)]
                if s.empty:
                    continue
                paper = s.paper_accuracy.iloc[0]
                rnd = s[s.split == "random"].accuracy
                tsk = s[s.split == "task"].accuracy
                cells.append(f"{paper:.1f} / {rnd.iloc[0] if len(rnd) else float('nan'):.1f} / "
                             f"{tsk.iloc[0] if len(tsk) else float('nan'):.1f}")
            out.append(f"| {clf} | " + " | ".join(cells) + " |")
    text = "\n".join(out)
    (RESULTS_DIR / "baselines_table.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
