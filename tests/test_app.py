import pytest

from src.preprocess import clean_text
from src.predict import MODEL_FILE


def test_clean_text():
    assert clean_text("Wall St. Bears <b>Claw</b> Back!\\Visit http://x.com") == "wall st bears claw back visit"
    assert clean_text(None) == ""


needs_model = pytest.mark.skipif(not MODEL_FILE.exists(), reason="model not trained")


@needs_model
def test_predict_endpoint():
    from app import app

    client = app.test_client()
    cases = {
        "The striker scored twice as the club won the league title on Sunday": "Sports",
        "Stocks fell as the central bank raised interest rates and oil prices climbed": "Business",
        "Researchers unveiled a new processor and software update for smartphones": "Sci/Tech",
        "The president met foreign ministers to discuss the ceasefire and peace talks": "World",
    }
    for text, expected in cases.items():
        r = client.post("/api/predict", json={"text": text})
        assert r.status_code == 200
        assert r.get_json()["label"] == expected


@needs_model
def test_validation():
    from app import app

    client = app.test_client()
    assert client.post("/api/predict", json={"text": "hi"}).status_code == 400
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/api/metrics").get_json()["models"]
