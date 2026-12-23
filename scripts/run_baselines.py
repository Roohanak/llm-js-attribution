"""Step 3: reproduce the traditional ML rows of Table 2.

Examples:
    python scripts/run_baselines.py --classes gpt5 --variant js_original --split task
    python scripts/run_baselines.py --all          # every class set x variant x split
"""
import argparse
import itertools

import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from jsattr import baselines
from jsattr.config import CLASS_SETS, PAPER_ACCURACY, RESULTS_DIR
from jsattr.data import load, split, subsample_by_task

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS_DIR / "baselines.csv"


def one_run(classes, variant, how, df_all):
    df = df_all[df_all.model_name.isin(CLASS_SETS[classes])]
    df = subsample_by_task(df)
    train, test = split(df, how=how)
    print(f"\n== {classes} | {variant} | split={how} | train={len(train)} test={len(test)}")
    results, models, vec, enc, X_test, y_test = baselines.run(train, test, variant)
    paper = PAPER_ACCURACY.get((variant, classes), {})
    for r in results:
        r.update(classes=classes, variant=variant, split=how, paper_accuracy=paper.get(r["classifier"]))
        print(f"  {r['classifier']:<20} acc {r['accuracy']:6.2f}  (paper {r['paper_accuracy']})  "
              f"{r['train_seconds']}s")

    # Confusion matrix for XGBoost: which models get mixed up with which?
    fig, ax = plt.subplots(figsize=(0.6 * len(enc.classes_) + 4,) * 2)
    ConfusionMatrixDisplay.from_estimator(
        models["XGBoost"], X_test, y_test, display_labels=enc.classes_, ax=ax,
        xticks_rotation=90, colorbar=False, cmap="Blues",
    )
    ax.set_title(f"XGBoost, {classes}, {variant}, split by {how}")
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "figures" / f"cm_xgb_{classes}_{variant}_{how}.png", dpi=120)
    plt.close(fig)
    return results


def save(rows):
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        key = ["classes", "variant", "split", "classifier"]
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new])
    cols = ["classes", "variant", "split", "classifier", "accuracy", "paper_accuracy",
            "precision", "f1", "train_seconds"]
    new[cols].round(2).to_csv(OUT, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classes", choices=CLASS_SETS, default="gpt5")
    p.add_argument("--variant", default="js_original")
    p.add_argument("--split", choices=["random", "task"], default="task")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()

    df_all = load()
    if a.all:
        grid = itertools.product(
            CLASS_SETS, ["js_original", "terser_mangled", "js_deobfuscated"], ["random", "task"]
        )
    else:
        grid = [(a.classes, a.variant, a.split)]
    for classes, variant, how in grid:
        save(one_run(classes, variant, how, df_all))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
