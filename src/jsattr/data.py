"""Loading the LLM-NodeJS dataset and splitting it into train and test sets."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import PROCESSED_DIR, RAW_DIR, SAMPLE_SIZE, SEED, TEST_SIZE, VARIANTS

PARQUET = PROCESSED_DIR / "llm_nodejs_medium.parquet"


def build_parquet(json_path=RAW_DIR / "LLM-NodeJS-medium.json", out_path=PARQUET):
    """Flatten the nested 890 MB JSON into one table (one row per program) and save it as Parquet.

    Parquet is a compressed column format: later scripts load it in seconds instead of
    re-parsing the JSON every time.
    """
    with open(json_path, encoding="utf-8") as f:
        records = json.load(f)
    rows = []
    for r in records:
        row = {"model_name": r["model_name"], "prompt": r["prompt"]}
        for v in VARIANTS:
            row[v] = r[v]["js_code"]
            row[f"{v}_tokens"] = r[v]["token_count"]
        rows.append(row)
    df = pd.DataFrame(rows)
    # The prompt is identical except for the task sentence at the end; keep a short task id.
    df["task_id"] = pd.factorize(df["prompt"])[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def load(models=None, path=PARQUET):
    df = pd.read_parquet(path)
    if models is not None:
        df = df[df["model_name"].isin(models)].reset_index(drop=True)
    return df


def subsample_by_task(df, sample_size=SAMPLE_SIZE, seed=SEED):
    """Keep whole tasks until we have about `sample_size` programs (what the authors' notebook does)."""
    tasks = df["task_id"].unique()
    per_task = len(df) / len(tasks)
    n_tasks = int(sample_size / per_task)
    if n_tasks >= len(tasks):
        return df
    keep = np.random.RandomState(seed).choice(tasks, size=n_tasks, replace=False)
    return df[df["task_id"].isin(keep)].reset_index(drop=True)


def split(df, how="task", test_size=TEST_SIZE, seed=SEED):
    """Split into train/test.

    how="random": shuffle programs, 80/20. Programs for the same task land on both sides,
                  so the test set contains "siblings" of training programs.
    how="task":   GroupShuffleSplit on task_id, so every task in the test set is unseen.
                  This is harder and closer to real forensic use.
    """
    if how == "random":
        train, test = train_test_split(
            df, test_size=test_size, random_state=seed, stratify=df["model_name"]
        )
    elif how == "task":
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(df, groups=df["task_id"]))
        train, test = df.iloc[tr], df.iloc[te]
    else:
        raise ValueError(how)
    return train.reset_index(drop=True), test.reset_index(drop=True)
