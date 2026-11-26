# Newsdesk Sorter: News Article Categorization

Automatically classify news articles into **World, Sports, Business and Sci/Tech** using
**Naive Bayes, SVM and Logistic Regression**, trained on the [AG News dataset](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv).
Includes a Flask web app where you paste an article and see every model's prediction, confidence, and the words that drove the decision.

## Results (AG News test set, 7,600 articles)

| Model | Accuracy | Macro F1 | Training time |
|---|---|---|---|
| Naive Bayes | 91.11% | 91.08% | 0.0s |
| SVM | 92.70% | 92.68% | 1.3s |
| Logistic Regression | 92.26% | 92.25% | 11.4s |

Features: TF-IDF over unigrams and bigrams (150,000 features). Hyper-parameters were chosen on a validation split (`python -m src.train --tune`).

## Quick start (VS Code)

```bash
# 1. open this folder in VS Code, then open the terminal (Ctrl + `)
python -m venv .venv

# activate it
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. start the website (a trained model is already included in models/)
python app.py
```

Open <http://127.0.0.1:5000>.

### Retrain from scratch (optional)

```bash
python -m src.train            # downloads AG News automatically, trains all 3 models (~1 minute)
python -m src.train --tune     # also runs a small hyper-parameter search first
pytest                         # run tests
```

## Project structure

```
news-categorizer/
├── app.py                  Flask server + JSON API
├── src/
│   ├── config.py           paths, labels, hyper-parameters
│   ├── data.py             dataset download and loading
│   ├── preprocess.py       text cleaning
│   ├── train.py            training, evaluation, confusion matrices
│   └── predict.py          inference + voting + key-term explanation
├── templates/index.html    web interface
├── static/                 style.css, app.js, results/ (metrics + charts)
├── models/                 trained model bundle (news_classifier.joblib)
├── data/                   samples.json (CSV files are downloaded on demand)
├── tests/test_app.py
└── .github/workflows/ci.yml   runs the tests on every push
```

## API

`POST /api/predict` with `{"text": "..."}` returns the final label, per-model probabilities and key terms.
`GET /api/metrics`, `GET /api/samples`, `GET /health`.

## Upload to GitHub

```bash
git init
git add .
git commit -m "News article categorization project"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## Deploy the website for free (Render)

GitHub Pages only hosts static files, so the Flask app needs a Python host.

1. Push the repo to GitHub.
2. On [render.com](https://render.com) choose **New > Web Service** and connect the repo.
3. Build command: `pip install -r requirements.txt`  Start command: `gunicorn app:app`
4. Open the URL Render gives you.

## How it works

1. **Clean**: lower-case, remove HTML and URLs, keep words, numbers and `$ % &`.
2. **Vectorize**: TF-IDF with 1-2 word n-grams, English stop words removed.
3. **Classify**: Multinomial Naive Bayes, Linear SVM and Logistic Regression.
4. **Combine**: majority vote; Logistic Regression breaks three-way ties.
5. **Explain**: top words = TF-IDF value x Logistic Regression coefficient for the winning class.
SVM has no native probabilities, so its confidence is a softmax over decision margins.
