import re
import sys
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.preprocess import clean_text

app = Flask(__name__)
model = joblib.load(ROOT / 'models' / 'sentiment_model.pkl')


def explain(review, cleaned, label):
    """Score each word of the review by how much it pushed towards `label`."""
    tfidf = model.named_steps['tfidf']
    clf = model.named_steps['clf']
    if not hasattr(clf, 'coef_'):
        return []

    classes = list(clf.classes_)
    idx = classes.index(label)
    if clf.coef_.shape[0] == 1:
        coefs = clf.coef_[0] if idx == 1 else -clf.coef_[0]
    else:
        coefs = clf.coef_[idx]

    vec = tfidf.transform([cleaned])
    names = tfidf.get_feature_names_out()
    scores = {}
    for i in vec.nonzero()[1]:
        if ' ' not in names[i]:
            scores[names[i]] = float(vec[0, i] * coefs[i])

    words = []
    for token in re.findall(r'\s+|\S+', review):
        score = 0.0
        if not token.isspace():
            score = scores.get(clean_text(token), 0.0)
        words.append({'text': token, 'score': round(score, 4)})
    return words


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    review = (request.get_json(silent=True) or {}).get('review', '').strip()
    if not review:
        return jsonify({'error': 'Please enter a review.'}), 400

    cleaned = clean_text(review)
    if not cleaned:
        return jsonify({'error': 'The review has no usable words.'}), 400

    label = model.predict([cleaned])[0]
    result = {'sentiment': label, 'words': explain(review, cleaned, label)}

    probs = None
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba([cleaned])[0]
    elif hasattr(model, 'decision_function'):
        d = np.asarray(model.decision_function([cleaned])[0], dtype=float)
        e = np.exp(d - d.max())
        probs = e / e.sum()

    if probs is not None:
        result['confidence'] = round(float(max(probs)) * 100, 1)
        result['scores'] = {c: round(float(p) * 100, 1) for c, p in zip(model.classes_, probs)}
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)