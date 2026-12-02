import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "spam_sms_detector.pkl")
tfidf = joblib.load(BASE_DIR / "tfidf.pkl")

# Check that this is a binary Logistic Regression model
assert model.coef_.shape[0] == 1
assert len(model.classes_) == 2

params = tfidf.get_params()

# This exporter supports the standard word-based TF-IDF tokenizer.
if params["analyzer"] != "word":
    raise ValueError("This exporter requires analyzer='word'.")

if params["tokenizer"] is not None or params["preprocessor"] is not None:
    raise ValueError("Custom tokenizer/preprocessor needs separate handling.")

stop_words = params["stop_words"]

if stop_words == "english":
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop_words = list(ENGLISH_STOP_WORDS)

data = {
    "vocabulary": tfidf.vocabulary_,
    "idf": tfidf.idf_.tolist(),
    "coefficients": model.coef_[0].tolist(),
    "intercept": float(model.intercept_[0]),
    "classes": [
        x.item() if hasattr(x, "item") else x
        for x in model.classes_
    ],
    "token_pattern": params["token_pattern"],
    "lowercase": params["lowercase"],
    "ngram_range": list(params["ngram_range"]),
    "binary": params["binary"],
    "sublinear_tf": params["sublinear_tf"],
    "norm": params["norm"],
    "strip_accents": params["strip_accents"],
    "stop_words": list(stop_words) if stop_words is not None else None,
    "use_idf": params["use_idf"],
}

with open(BASE_DIR / "spam_model.json", "w", encoding="utf-8") as f:
    json.dump(data, f)

print("Model successfully exported to spam_model.json")
