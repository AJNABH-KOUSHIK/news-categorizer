"""Central configuration for paths, labels and hyper-parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "static" / "results"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLES_JSON = DATA_DIR / "samples.json"

BASE_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"

# AG News labels are 1..4 in the CSV; we store them as 0..3.
LABELS = ["World", "Sports", "Business", "Sci/Tech"]

# TF-IDF settings
TFIDF_PARAMS = dict(
    ngram_range=(1, 2),
    min_df=2,
    max_features=150_000,
    sublinear_tf=True,
    stop_words="english",
)

# Default hyper-parameters (found with `python -m src.train --tune`)
NB_ALPHA = 0.03
SVM_C = 0.5
LR_C = 5.0

RANDOM_STATE = 42
