import json
import re
import math
import unicodedata
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "spam_model.json", encoding="utf-8") as f:
    DATA = json.load(f)

VOCAB = DATA["vocabulary"]
IDF = DATA["idf"]
COEF = DATA["coefficients"]
INTERCEPT = DATA["intercept"]
CLASSES = DATA["classes"]

TOKEN_PATTERN = re.compile(DATA["token_pattern"])
STOP_WORDS = set(DATA["stop_words"] or [])


def normalize(text):
    if DATA["strip_accents"] == "unicode":
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))

    elif DATA["strip_accents"] == "ascii":
        text = unicodedata.normalize("NFKD", text)
        text = text.encode("ascii", "ignore").decode("ascii")

    if DATA["lowercase"]:
        text = text.lower()

    return text


def predict_sms(message):
    text = normalize(message)

    tokens = TOKEN_PATTERN.findall(text)

    tokens = [
        token for token in tokens
        if token not in STOP_WORDS
    ]

    min_n, max_n = DATA["ngram_range"]

    features = list(tokens)

    for n in range(max(2, min_n), max_n + 1):
        for i in range(len(tokens) - n + 1):
            features.append(" ".join(tokens[i:i+n]))

    counts = Counter(features)

    vector = {}

    for word, count in counts.items():
        index = VOCAB.get(word)

        if index is None:
            continue

        tf = 1 if DATA["binary"] else count

        if DATA["sublinear_tf"]:
            tf = 1 + math.log(tf)

        value = tf * IDF[index] if DATA["use_idf"] else tf

        vector[index] = value

    if DATA["norm"] == "l2":
        length = math.sqrt(sum(v * v for v in vector.values()))

        if length:
            vector = {
                i: v / length
                for i, v in vector.items()
            }

    elif DATA["norm"] == "l1":
        length = sum(abs(v) for v in vector.values())

        if length:
            vector = {
                i: v / length
                for i, v in vector.items()
            }

    score = INTERCEPT + sum(
        COEF[i] * value
        for i, value in vector.items()
    )

    # Numerically stable sigmoid
    if score >= 0:
        p = 1 / (1 + math.exp(-score))
    else:
        exp_score = math.exp(score)
        p = exp_score / (1 + exp_score)

    prediction = CLASSES[1] if p >= 0.5 else CLASSES[0]

    return prediction, [1 - p, p]
