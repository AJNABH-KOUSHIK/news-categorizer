"""Train Naive Bayes, SVM and Logistic Regression on AG News.

Usage
-----
    python -m src.train            # train with default hyper-parameters
    python -m src.train --tune     # small grid search on a validation split first
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config as C
from .data import build_samples, download, load_split

MODEL_NAMES = {
    "naive_bayes": "Naive Bayes",
    "svm": "SVM",
    "logreg": "Logistic Regression",
}


def make_models(nb_alpha=C.NB_ALPHA, svm_c=C.SVM_C, lr_c=C.LR_C):
    return {
        "naive_bayes": MultinomialNB(alpha=nb_alpha),
        "svm": LinearSVC(C=svm_c, random_state=C.RANDOM_STATE),
        "logreg": LogisticRegression(C=lr_c, max_iter=1000, random_state=C.RANDOM_STATE),
    }


def tune(X, y):
    """Tiny grid search on a 15% validation split."""
    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=C.RANDOM_STATE
    )
    grids = {
        "nb_alpha": ([0.03, 0.1, 0.3, 1.0], lambda v: MultinomialNB(alpha=v)),
        "svm_c": ([0.1, 0.5, 1.0], lambda v: LinearSVC(C=v, random_state=C.RANDOM_STATE)),
        "lr_c": ([5.0, 15.0, 30.0], lambda v: LogisticRegression(C=v, max_iter=1000)),
    }
    best = {}
    for name, (values, factory) in grids.items():
        scores = []
        for v in values:
            acc = accuracy_score(yva, factory(v).fit(Xtr, ytr).predict(Xva))
            scores.append(acc)
            print(f"[tune] {name}={v:<5} val acc={acc:.4f}")
        best[name] = values[int(np.argmax(scores))]
    print("[tune] best:", best)
    return best


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=140)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), C.LABELS, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4), C.LABELS, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "#14213D")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="run a small grid search first")
    args = parser.parse_args()

    download()
    print("[train] loading data ...")
    _, X_train_txt, y_train = load_split(C.TRAIN_CSV)
    _, X_test_txt, y_test = load_split(C.TEST_CSV)
    y_train, y_test = np.array(y_train), np.array(y_test)
    print(f"[train] train={len(y_train):,}  test={len(y_test):,}")

    print("[train] fitting TF-IDF (1-2 grams) ...")
    vec = TfidfVectorizer(**C.TFIDF_PARAMS)
    X_train = vec.fit_transform(X_train_txt)
    X_test = vec.transform(X_test_txt)
    print(f"[train] vocabulary size: {len(vec.vocabulary_):,}")

    params = tune(X_train, y_train) if args.tune else {}
    models = make_models(**params)

    C.MODEL_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {"labels": C.LABELS, "n_train": int(len(y_train)), "n_test": int(len(y_test)),
               "n_features": len(vec.vocabulary_), "models": {}}

    for key, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_s = time.time() - t0
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        rep = classification_report(y_test, pred, target_names=C.LABELS, output_dict=True)
        cm = confusion_matrix(y_test, pred)
        plot_confusion(cm, MODEL_NAMES[key], C.RESULTS_DIR / f"cm_{key}.png")
        metrics["models"][key] = {
            "name": MODEL_NAMES[key],
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "train_seconds": round(train_s, 1),
            "per_class": {l: {k: round(rep[l][k], 4) for k in ("precision", "recall", "f1-score")}
                          for l in C.LABELS},
            "confusion_matrix": cm.tolist(),
        }
        print(f"[train] {MODEL_NAMES[key]:<20} acc={acc:.4f}  macro-F1={f1:.4f}  ({train_s:.1f}s)")

    joblib.dump({"vectorizer": vec, "models": models, "labels": C.LABELS},
                C.MODEL_DIR / "news_classifier.joblib", compress=3)
    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    build_samples()
    print("[train] saved model + metrics. Run `python app.py` to start the website.")


if __name__ == "__main__":
    main()
