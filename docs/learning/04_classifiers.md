# Step 4: Five classifiers and how to score them

## Concept

All five take the same 400-number TF-IDF vectors. They differ in *how* they draw boundaries between models.

| Classifier | Intuition | Strengths / weaknesses here |
|---|---|---|
| **KNN** (k=5) | Find the 5 most similar training programs; vote. No real training. | Great at "near copy" matching, bad at generalising (see step 2). |
| **Logistic Regression** | One weight per (token, model). Score = weighted sum, softmax turns scores into probabilities. | Linear, fast, interpretable: the weights tell you which tokens point to which model. |
| **Linear SVM** | Also linear, but places the boundary to leave the widest margin between classes. | Similar to LR; often slightly better on text. No probabilities by default. |
| **Random Forest** (400 trees) | Many decision trees ("if `param` > 0.05 and `fallback` < 0.01 then ..."), each on a random slice of data and features; majority vote. | Captures interactions between tokens; robust; feature importances available. |
| **XGBoost** (400 trees, depth 9) | Gradient boosting: trees built one after another, each fixing the previous ones' mistakes. | Usually the best on tabular features; slowest here. Best traditional model in the paper. |

**Non-linear beats linear** here (forests > LR/SVM), which suggests fingerprints are *combinations* of habits rather than single tokens.

### Metrics

- **Accuracy**: share of programs labelled correctly. Fine when classes are balanced (they are).
- **Precision** for a model: of the programs we called "gpt-4o", how many really were?
- **Recall**: of the real gpt-4o programs, how many did we find?
- **F1**: harmonic mean of precision and recall. "Weighted" averages it over classes by size.
- **Confusion matrix**: rows = true model, columns = predicted. The off-diagonal cells show *which* models get mixed up. This is the most informative plot in attribution work.

## Do it

```bash
python scripts/run_baselines.py --classes gpt5  --split task
python scripts/run_baselines.py --classes ten   --split task
python scripts/run_baselines.py --classes twenty --split task
```

Then open `results/figures/cm_xgb_gpt5_js_original_task.png`. Read `src/jsattr/baselines.py::run`.

Bonus (interpretability, your aim 2): after training, look inside logistic regression:

```python
import numpy as np
lr = models["Logistic Regression"]; names = vec.get_feature_names_out()
for k, m in enumerate(enc.classes_):
    print(m, names[np.argsort(lr.coef_[k])[::-1][:10]])
```

(`run` returns `results, models, vec, enc, X_test, y_test`.)

## Check yourself

1. In the confusion matrix, which pairs are confused? Does it match the paper's claim that gpt-4o vs gpt-4o-mini is the hardest pair?
2. Why does accuracy drop as we go from 5 → 10 → 20 classes, even though 10-class adds *different* families?
3. If a new model appears that was never in training, what will these classifiers do? (They must pick one of the known models. That's why your aim 1, rejecting unknown models, matters.)
