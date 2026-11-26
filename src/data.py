"""Download and load the AG News dataset.

Run `python -m src.data` to download the CSV files into ./data
"""
import csv
import json
import random
import urllib.request

from .config import BASE_URL, DATA_DIR, LABELS, SAMPLES_JSON, TEST_CSV, TRAIN_CSV
from .preprocess import clean_text


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for path in (TRAIN_CSV, TEST_CSV):
        if path.exists() and not force:
            print(f"[data] {path.name} already present")
            continue
        url = BASE_URL + path.name
        print(f"[data] downloading {url} ...")
        urllib.request.urlretrieve(url, path)
    print("[data] done")


def display_text(text: str) -> str:
    """Readable version of an article (fixes AG News' broken HTML entities)."""
    text = text.replace("\\", " ")
    for bad, good in ((" quot;", '"'), ("quot;", '"'), (" #39;", "'"), ("#39;", "'"), (" amp;", "&"), ("amp;", "&"), (" lt;", "<"), (" gt;", ">")):
        text = text.replace(bad, good)
    return " ".join(text.split())


def load_split(path):
    """Return (raw_texts, cleaned_texts, labels) for a CSV file."""
    if not path.exists():
        download()
    raw, texts, labels = [], [], []
    with open(path, encoding="utf-8", newline="") as f:
        for label, title, desc in csv.reader(f):
            full = f"{title}. {desc}"
            raw.append(display_text(full))
            texts.append(clean_text(full))
            labels.append(int(label) - 1)
    return raw, texts, labels


def build_samples(n_per_class: int = 4, seed: int = 7) -> None:
    """Save a few real test articles for the web UI's example buttons."""
    raw, _, labels = load_split(TEST_CSV)
    rng = random.Random(seed)
    by_class = {i: [] for i in range(len(LABELS))}
    for text, y in zip(raw, labels):
        if 80 < len(text) < 330:
            by_class[y].append(text)
    samples = []
    for y, items in by_class.items():
        for text in rng.sample(items, n_per_class):
            samples.append({"text": text, "label": LABELS[y]})
    SAMPLES_JSON.parent.mkdir(exist_ok=True)
    SAMPLES_JSON.write_text(json.dumps(samples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    download()
