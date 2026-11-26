"""Inference helper used by the Flask app and the tests."""
import joblib
import numpy as np

from .config import MODEL_DIR
from .preprocess import clean_text

MODEL_FILE = MODEL_DIR / "news_classifier.joblib"
DISPLAY = {"naive_bayes": "Naive Bayes", "svm": "SVM", "logreg": "Logistic Regression"}


def _softmax(z, scale=4.0):
    z = z * scale
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class NewsClassifier:
    def __init__(self, path=MODEL_FILE):
        bundle = joblib.load(path)
        self.vectorizer = bundle["vectorizer"]
        self.models = bundle["models"]
        self.labels = bundle["labels"]
        self._terms = np.array(self.vectorizer.get_feature_names_out())

    def _probabilities(self, key, x):
        model = self.models[key]
        if key == "svm":  # LinearSVC has no predict_proba: turn margins into pseudo-probabilities
            return _softmax(model.decision_function(x)[0])
        return model.predict_proba(x)[0]

    def key_terms(self, x, class_idx, top=8):
        """Words/phrases that pushed Logistic Regression towards the chosen class."""
        coef = self.models["logreg"].coef_[class_idx]
        row = x.tocoo()
        contrib = row.data * coef[row.col]
        order = np.argsort(contrib)[::-1][:top]
        return [{"term": str(self._terms[row.col[i]]), "weight": float(contrib[i])}
                for i in order if contrib[i] > 0]

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        x = self.vectorizer.transform([cleaned])
        results, votes = {}, []
        for key in self.models:
            probs = self._probabilities(key, x)
            idx = int(np.argmax(probs))
            votes.append(idx)
            results[key] = {
                "name": DISPLAY[key],
                "label": self.labels[idx],
                "confidence": float(probs[idx]),
                "probabilities": {l: float(p) for l, p in zip(self.labels, probs)},
            }
        counts = np.bincount(votes, minlength=len(self.labels))
        final = int(results_idx(counts, results, self.labels))
        agree = int(counts[final])
        return {
            "label": self.labels[final],
            "agreement": agree,
            "n_models": len(votes),
            "known_words": int(x.nnz),
            "key_terms": self.key_terms(x, final),
            "models": results,
        }


def results_idx(counts, results, labels):
    """Majority vote; ties are broken by Logistic Regression."""
    best = counts.max()
    winners = [i for i, c in enumerate(counts) if c == best]
    if len(winners) == 1:
        return winners[0]
    return labels.index(results["logreg"]["label"])
