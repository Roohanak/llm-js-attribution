# Step 2: Train/test splits and data leakage

## Concept

**Why split.** A model can memorise its training data. We only learn how good it is by testing on data it never saw. Standard: 80% train, 20% test.

**Data leakage.** Leakage is when information from the test set sneaks into training, making scores look better than they will be in real use. It is the most common mistake in ML papers.

**Leakage in this dataset.** Each model answered every task ~10 times. With a *random* split, the test set contains a program for task 42 by gpt-4o, while 8 other gpt-4o answers to task 42 sit in training. They share variable names that come from the task (`videoPath`, `rangeHeader`...). The classifier can partly match "this looks like the gpt-4o answer to task 42" instead of learning gpt-4o's style.

**Grouped split.** Put whole tasks on one side: `GroupShuffleSplit(groups=task_id)`. Then every test task is new to the model, like real forensics where you meet code for a new purpose.

**Stratify.** With random splits we use `stratify=model_name` so each class keeps its 20% share in the test set.

## Do it

Read `src/jsattr/data.py::split` and `subsample_by_task`. Then run both splits:

```bash
python scripts/run_baselines.py --classes gpt5 --variant js_original --split random
python scripts/run_baselines.py --classes gpt5 --variant js_original --split task
```

What we found (5 GPT models, original code):

| Classifier | Paper | Ours, random split | Ours, split by task |
|---|---|---|---|
| XGBoost | 88.72 | 88.44 | 82.37 |
| Random Forest | 86.24 | 86.24 | 79.11 |
| Linear SVM | 82.64 | 83.88 | 75.29 |
| Logistic Regression | 80.40 | 81.08 | 73.62 |
| KNN | 71.32 | 71.92 | 46.92 |

Two lessons:

1. **The random split reproduces the paper's Table 2 almost exactly.** So their main table used a random split, even though their released notebook uses a split by task. The paper reports the split-by-task drop separately (section 4.3: "XGBoost 5–10%, KNN 15–20%"), and our numbers agree with that too.
2. **KNN collapses (72 → 47).** KNN predicts by finding the most similar training programs. With a random split, the most similar program is usually the same model's answer to the same task. Remove those and KNN has little left. This is leakage made visible.

For your own research, always report the split-by-task number. It is the honest one.

## Check yourself

1. Why does `subsample_by_task` keep whole tasks instead of random programs?
2. In your HTML research, what would be the equivalent of a "task"? (The design brief or prompt.) What else could leak? (Same template, same reference site...)
3. Why does KNN suffer more than XGBoost from removing leakage?
