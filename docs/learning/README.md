# Learning guide: reproducing LLM code attribution step by step

This guide walks you through rebuilding this project yourself. Each step has three parts:

- **Concept**: the idea you need, explained plainly.
- **Do it**: the commands to run and what you should see.
- **Check yourself**: short questions. If you can answer them, move on.

Do the steps in order. Type the code yourself rather than copying the finished files: that is where the learning happens. When you get stuck, compare against the file named in the step.

| Step | Topic | You will learn |
|---|---|---|
| [0](00_setup.md) | Setup | virtual environments, project layout, why data never goes in git |
| [1](01_data.md) | The dataset | what a sample is, class balance, code variants, looking before training |
| [2](02_splits.md) | Train/test splits | overfitting, data leakage, random vs grouped splits |
| [3](03_tfidf.md) | Turning code into numbers | tokens, bag of words, TF-IDF, vocabulary size |
| [4](04_classifiers.md) | Five classifiers | KNN, logistic regression, SVM, random forest, XGBoost; accuracy, precision, F1, confusion matrices |
| [5](05_robustness.md) | Robustness | minified, mangled and deobfuscated code; what survives |
| [6](06_transformers_preview.md) | Next: transformers | tokenizers, the 512-token limit, fine-tuning on a GPU |

The paper: Tihanyi et al., *The Hidden DNA of LLM-Generated JavaScript*, LLM4Code '26 (doi:10.1145/3786181.3788707).
