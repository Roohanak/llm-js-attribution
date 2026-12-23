"""TF-IDF features + the five traditional classifiers from the paper."""
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .config import SEED, TFIDF_MAX_FEATURES, TFIDF_TOKEN_PATTERN


def make_vectorizer():
    # Each program becomes a vector of 400 numbers: one per frequent token
    # (keywords like `const`, `async`, names like `req`, `res`, `logger`...).
    # TF-IDF weight = how often the token appears in this program,
    # down-weighted if it appears in nearly every program.
    return TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, token_pattern=TFIDF_TOKEN_PATTERN)


def make_classifiers(n_jobs=-1):
    # Same hyper-parameters as the authors' notebook.
    return {
        "KNN": KNeighborsClassifier(n_jobs=n_jobs),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Linear SVM": LinearSVC(max_iter=2000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=n_jobs),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=9, eval_metric="mlogloss", random_state=SEED, n_jobs=n_jobs
        ),
    }


def run(train, test, variant, classifiers=None):
    """Fit TF-IDF on the training code only, then train and score every classifier.

    Returns (results list, fitted models, vectorizer, label encoder, X_test, y_test).
    """
    enc = LabelEncoder().fit(train["model_name"])
    y_train = enc.transform(train["model_name"])
    y_test = enc.transform(test["model_name"])

    vec = make_vectorizer()
    # The notebook turns the sparse matrix into a dense one. That matters for XGBoost:
    # in a sparse matrix a 0 is treated as "missing", in a dense one it is a real value.
    X_train = vec.fit_transform(train[variant].fillna("")).toarray()
    X_test = vec.transform(test[variant].fillna("")).toarray()

    classifiers = classifiers or make_classifiers()
    results = []
    for name, clf in classifiers.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        fit_s = time.time() - t0
        pred = clf.predict(X_test)
        results.append({
            "classifier": name,
            "accuracy": 100 * accuracy_score(y_test, pred),
            "precision": 100 * precision_score(y_test, pred, average="weighted", zero_division=0),
            "f1": 100 * f1_score(y_test, pred, average="weighted"),
            "train_seconds": round(fit_s, 1),
        })
    return results, classifiers, vec, enc, X_test, y_test
