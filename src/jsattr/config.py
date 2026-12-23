"""Experiment settings copied from the paper and the authors' released notebook (3_ML_TRAINING.ipynb)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# The five code versions stored for every program in the "medium" dataset.
VARIANTS = [
    "js_original",        # code exactly as the LLM wrote it
    "rjsmin_simplified",  # minified: comments and whitespace removed
    "terser_mangled",     # minified + variable/function names shortened (a, b, c...)
    "js_obfuscated",      # javascript-obfuscator: strings encoded, control flow scrambled
    "js_deobfuscated",    # the obfuscated code run back through a deobfuscator
]

# Class sets used in Table 2 of the paper.
CLASS_SETS = {
    # 5-class: all from the same family, the hardest 5-way task
    "gpt5": ["gpt-4o", "gpt-4o-mini", "gpt-5-mini", "gpt-5-nano", "gpt-oss-120b"],
    # 10-class: the 5 GPT models plus one model from each other family
    "ten": [
        "gpt-4o", "gpt-4o-mini", "gpt-5-mini", "gpt-5-nano", "gpt-oss-120b",
        "gemini-2.5-flash-lite", "llama-3.3-70b", "mixtral-8x7b",
        "qwen-2.5-coder-32b", "deepseek-v3.1",
    ],
    # 20-class: every model in the dataset
    "twenty": [
        "gpt-4o", "gpt-4o-mini", "gpt-5-mini", "gpt-5-nano", "gpt-oss-120b",
        "gemini-2.0-flash", "gemini-2.5-flash-lite", "gemma-3-27b",
        "llama-3.1-8b", "llama-3.3-70b", "llama-4-scout",
        "codestral-2508", "mixtral-8x7b",
        "qwen-2.5-7b", "qwen-2.5-coder-32b", "qwen3-coder",
        "grok-3-mini", "grok-code-fast-1",
        "deepseek-v3.1",
        "phi-4-reasoning-plus",
    ],
}

# The authors' notebook always trains on 12,500 programs, whatever the number of classes.
SAMPLE_SIZE = 12_500
TEST_SIZE = 0.2
SEED = 42

# TF-IDF settings from the paper: 400-word vocabulary, a "word" is any run of letters/digits/_.
TFIDF_MAX_FEATURES = 400
TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b"

# Paper's Table 2 numbers (accuracy %) for the traditional ML models, used to compare against.
PAPER_ACCURACY = {
    ("js_original", "gpt5"): {"XGBoost": 88.72, "Random Forest": 86.24, "Linear SVM": 82.64, "Logistic Regression": 80.40, "KNN": 71.32},
    ("js_original", "ten"): {"XGBoost": 86.60, "Random Forest": 81.20, "Linear SVM": 76.44, "Logistic Regression": 73.82, "KNN": 60.74},
    ("js_original", "twenty"): {"XGBoost": 75.78, "Random Forest": 68.25, "Linear SVM": 58.97, "Logistic Regression": 56.43, "KNN": 48.03},
    ("terser_mangled", "gpt5"): {"XGBoost": 86.48, "Random Forest": 83.04, "Linear SVM": 79.08, "Logistic Regression": 76.88, "KNN": 67.84},
    ("terser_mangled", "ten"): {"XGBoost": 84.80, "Random Forest": 79.72, "Linear SVM": 74.78, "Logistic Regression": 71.60, "KNN": 57.74},
    ("terser_mangled", "twenty"): {"XGBoost": 73.29, "Random Forest": 66.93, "Linear SVM": 55.77, "Logistic Regression": 53.68, "KNN": 45.39},
    ("js_deobfuscated", "gpt5"): {"XGBoost": 86.48, "Random Forest": 83.44, "Linear SVM": 78.64, "Logistic Regression": 77.76, "KNN": 70.28},
    ("js_deobfuscated", "ten"): {"XGBoost": 83.16, "Random Forest": 79.22, "Linear SVM": 73.56, "Logistic Regression": 71.40, "KNN": 60.40},
    ("js_deobfuscated", "twenty"): {"XGBoost": 72.98, "Random Forest": 66.35, "Linear SVM": 54.76, "Logistic Regression": 53.43, "KNN": 47.63},
}
