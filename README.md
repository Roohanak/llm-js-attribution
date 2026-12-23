# JavaScript LLM authorship attribution

This project reproduces the TF-IDF and traditional machine-learning experiments from [The Hidden DNA of LLM-Generated JavaScript](https://doi.org/10.1145/3786181.3788707). The task is to predict which LLM wrote a Node.js program. The [LLM-NodeJS dataset](https://github.com/LLM-NodeJS-dataset/LLM-NodeJS-dataset) provides 50,000 programs from 20 authors across 250 tasks.

## Baseline results

The reproduction evaluates five classifiers across three author sets, three JavaScript variants, and two split strategies. TF-IDF learns a vocabulary of up to 400 word tokens on the training files. All five classifiers use the same features and split within each experiment.

| Candidate authors | Classifier | Paper random (%) | Reproduction random (%) | Reproduction held-out tasks (%) |
|---|---|---:|---:|---:|
| 5 | Random Forest | 86.24 | 85.88 | 79.11 |
| 5 | XGBoost | 88.72 | 89.12 | 81.89 |
| 10 | Random Forest | 81.2 | 81.59 | 74.2 |
| 10 | XGBoost | 86.6 | 84.15 | 75.28 |
| 20 | Random Forest | 68.25 | 67.37 | 52.39 |
| 20 | XGBoost | 75.78 | 69.11 | 51.74 |

The table shows accuracy on original JavaScript. In the random split, test files can answer prompts also represented in training. In the held-out-task split, all answers to a prompt stay on the same side. Both evaluations are closed-set, so each prediction chooses among authors represented in training. Each author set is sampled to roughly 12,500 programs before splitting, which leaves fewer distinct tasks in the larger author sets. The held-out-task splits were verified to have zero task IDs in common between training and testing.

See the [full results table](results/baselines_table.md), [90 individual scores](results/baselines.csv), and [18 XGBoost confusion matrices](results/figures/).

## Run on Windows

Use PowerShell from the project root. The medium dataset URL is from the dataset release. Downloading that archive and preparing the local table are one-time setup steps.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
New-Item -ItemType Directory -Path .\data\raw -Force
curl.exe --fail --location --output .\data\raw\medium.zip "https://github.com/LLM-NodeJS-dataset/LLM-NodeJS-dataset/releases/download/LLM-NodeJS-medium/LLM-NodeJS-medium.json.zip"
Expand-Archive -LiteralPath .\data\raw\medium.zip -DestinationPath .\data\raw
.\.venv\Scripts\python.exe .\scripts\prepare_data.py
.\.venv\Scripts\python.exe .\scripts\explore_data.py
.\.venv\Scripts\python.exe .\scripts\run_baselines.py --all
.\.venv\Scripts\python.exe .\scripts\make_results_table.py
```

The runs used Python 3.14.8, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scikit-learn 1.10.0, xgboost 3.4.1, matplotlib 3.11.2.

The [learning guide](docs/learning/README.md) walks through data preparation, splitting, TF-IDF, and the classifiers. For a single experiment, use `--classes gpt5 --variant js_original --split task` in place of `--all`.

## Scope and credits

The transformer runs and the separate validation experiment are pending. The authors provide [BERT and CodeT5 training notebooks](https://github.com/LLM-NodeJS-dataset/LLM-NodeJS-dataset#google-colab-script-for-research-reproducibility). Open-set rejection and HTML/CSS/JavaScript attribution are research extensions.

The original study and dataset are credited to Tihanyi and coauthors. The reproduction scripts and learning guide were developed with Claude and Codex. Downloaded data and the local Python environment are excluded from Git.
