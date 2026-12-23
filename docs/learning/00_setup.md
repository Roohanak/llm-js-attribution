# Step 0: Setup

## Concept

**Virtual environment.** Each project gets its own private copy of Python packages (in `.venv/`), so versions for this project never clash with another one. Anyone can rebuild the same environment from `pyproject.toml`.

**Project layout.** Reviewers (and recruiters) skim a repo in under a minute. A predictable layout helps:

```
src/jsattr/      reusable code (importable package): config, data loading, models
scripts/         small programs you run, one per step
docs/learning/   this guide
results/         small outputs worth committing: CSV tables, figures
data/            downloaded and generated data: NEVER committed (see .gitignore)
```

Keeping logic in `src/` and thin `scripts/` on top means you can later reuse the same code in a notebook or for your HTML research.

**Why data stays out of git.** The dataset is ~900 MB and belongs to its authors. Instead you commit a script (`scripts/download_data.sh`) that fetches it. Anyone can reproduce your work; your repo stays small.

## Do it

```bash
git clone <your repo>  # or: mkdir llm-js-attribution && cd llm-js-attribution
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # installs src/jsattr plus numpy, pandas, scikit-learn, xgboost...
bash scripts/download_data.sh      # ~240 MB download, ~890 MB unzipped
```

`pip install -e .` ("editable") means edits to `src/jsattr/*.py` take effect immediately without reinstalling.

Hardware: steps 1 to 5 run on a laptop CPU (the slowest run, 20-class XGBoost, takes a few minutes). Step 6 needs a GPU (Google Colab).

## Check yourself

1. What would go wrong if you committed `data/` to GitHub?
2. Why is `config.py` a good place for the paper's settings (400 features, seed 42, 12,500 samples)?
