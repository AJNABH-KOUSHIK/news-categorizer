"""Flask web app for the News Article Categorizer.

Run:  python app.py   then open http://127.0.0.1:5000
"""
import json

from flask import Flask, jsonify, render_template, request

from src.config import RESULTS_DIR, SAMPLES_JSON
from src.predict import MODEL_FILE, NewsClassifier

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

_classifier = None


def get_classifier() -> NewsClassifier:
    """Load the trained models lazily (first request)."""
    global _classifier
    if _classifier is None:
        if not MODEL_FILE.exists():
            raise FileNotFoundError("Model not found. Run `python -m src.train` first.")
        _classifier = NewsClassifier()
    return _classifier


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# Load the model once at startup so the first request is fast.
if MODEL_FILE.exists():
    get_classifier()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if len(text.split()) < 3:
        return jsonify(error="Paste a headline or paragraph with at least 3 words."), 400
    if len(text) > 5000:
        return jsonify(error="Text is too long. Keep it under 5,000 characters."), 400
    try:
        return jsonify(get_classifier().predict(text))
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 503


@app.get("/api/metrics")
def api_metrics():
    return jsonify(_read_json(RESULTS_DIR / "metrics.json", {}))


@app.get("/api/samples")
def api_samples():
    return jsonify(_read_json(SAMPLES_JSON, []))


@app.get("/health")
def health():
    return jsonify(status="ok", model_ready=MODEL_FILE.exists())


if __name__ == "__main__":
    app.run(debug=True)
