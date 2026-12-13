import csv
import io
import math
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.preprocess import clean_text

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  # 2 MB upload limit
MAX_REVIEWS = 5000
model = joblib.load(ROOT / 'models' / 'sentiment_model.pkl')

GENERIC_WORDS = {'not', 'would', 'even', 'one', 'also', 'get', 'like', 'use', 'just', 'much', 'really'}
COLUMN_HINTS = ['reviews.text', 'review_text', 'review', 'reviews', 'text',
                'comment', 'comments', 'content', 'body', 'feedback']


def get_probs(texts):
    """Return an array of class scores (one row per text), or None."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(texts)
    if hasattr(model, 'decision_function'):
        d = np.asarray(model.decision_function(texts), dtype=float)
        if d.ndim == 1:
            d = np.column_stack([-d, d])
        e = np.exp(d - d.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    return None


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


# ---------- batch helpers ----------

def read_csv_text(raw_bytes):
    try:
        return raw_bytes.decode('utf-8-sig')
    except UnicodeDecodeError:
        return raw_bytes.decode('latin-1')


def parse_csv(text):
    """Return (header, rows) from CSV text."""
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=',;\t')
    except csv.Error:
        dialect = csv.excel
    table = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    if not table:
        return [], []
    header = [h.strip() or f'column_{i + 1}' for i, h in enumerate(table[0])]
    width = len(header)
    rows = [(r + [''] * width)[:width] for r in table[1:]]
    return header, rows


def pick_column(header, rows, wanted=None):
    if wanted in header:
        return header.index(wanted)
    lowered = [h.lower() for h in header]
    for hint in COLUMN_HINTS:
        if hint in lowered:
            return lowered.index(hint)
    for hint in COLUMN_HINTS:
        for i, h in enumerate(lowered):
            if hint in h:
                return i
    best, best_len = 0, -1.0
    for i in range(len(header)):
        values = [r[i] for r in rows[:200] if r[i].strip()]
        avg = sum(len(v) for v in values) / len(values) if values else 0
        if avg > best_len:
            best, best_len = i, avg
    return best


def top_words(cleaned_by_label, labels):
    """Words that are more common in a class than in the whole set."""
    all_docs = [d for docs in cleaned_by_label.values() for d in docs]
    n_all = len(all_docs)
    df_all = Counter(w for d in all_docs for w in set(d.split()))
    result = {}
    for label in labels:
        docs = cleaned_by_label.get(label, [])
        n_c = len(docs)
        if n_c < 5:
            result[label] = []
            continue
        df_c = Counter(w for d in docs for w in set(d.split()))
        min_count = 3 if n_c >= 20 else 2
        scored = []
        for w, c in df_c.items():
            if c < min_count or w in GENERIC_WORDS:
                continue
            lift = (c / n_c) / (df_all[w] / n_all)
            if lift > 1:
                scored.append((c * math.log(lift), w, c))
        scored.sort(reverse=True)
        result[label] = [{'word': w, 'count': c} for _, w, c in scored[:8]]
    return result


@app.errorhandler(413)
def too_large(_):
    return jsonify({'error': 'File is too large. Please upload a file under 2 MB.'}), 413


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/batch')
def batch_page():
    return render_template('batch.html')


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

    probs = get_probs([cleaned])
    if probs is not None:
        probs = probs[0]
        result['confidence'] = round(float(max(probs)) * 100, 1)
        result['scores'] = {c: round(float(p) * 100, 1) for c, p in zip(model.classes_, probs)}
    return jsonify(result)


@app.route('/batch/analyze', methods=['POST'])
def batch_analyze():
    upload = request.files.get('file')
    pasted = (request.form.get('text') or '').strip()
    columns, used_column = [], None

    if upload and upload.filename:
        if not upload.filename.lower().endswith(('.csv', '.txt')):
            return jsonify({'error': 'Please upload a .csv file.'}), 400
        header, rows = parse_csv(read_csv_text(upload.read()))
        if not header:
            return jsonify({'error': 'The file is empty.'}), 400
        if len(header) == 1 and not rows:
            return jsonify({'error': 'The file has a header but no reviews.'}), 400
        col = pick_column(header, rows, request.form.get('column'))
        columns, used_column = header, header[col]
        reviews = [r[col].strip() for r in rows]
    elif pasted:
        reviews = [line.strip() for line in pasted.splitlines()]
    else:
        return jsonify({'error': 'Upload a CSV file or paste some reviews first.'}), 400

    reviews = [r for r in reviews if r]
    if not reviews:
        return jsonify({'error': 'No reviews were found in the selected column.'}), 400

    note = ''
    if len(reviews) > MAX_REVIEWS:
        reviews = reviews[:MAX_REVIEWS]
        note = f'Only the first {MAX_REVIEWS:,} reviews were analyzed.'

    cleaned_all = [clean_text(r) for r in reviews]
    keep = [i for i, c in enumerate(cleaned_all) if c]
    skipped = len(reviews) - len(keep)
    if not keep:
        return jsonify({'error': 'None of the reviews contain usable words.'}), 400

    texts = [cleaned_all[i] for i in keep]
    labels = model.predict(texts)
    probs = get_probs(texts)

    rows_out, by_label = [], {}
    for pos, i in enumerate(keep):
        label = str(labels[pos])
        conf = round(float(probs[pos].max()) * 100, 1) if probs is not None else None
        rows_out.append({'text': reviews[i][:2000], 'sentiment': label, 'confidence': conf})
        by_label.setdefault(label, []).append(texts[pos])

    order = ['positive', 'neutral', 'negative']
    total = len(keep)
    counts = {k: len(by_label.get(k, [])) for k in order}
    percents = {k: round(counts[k] * 100 / total, 1) for k in order}

    return jsonify({
        'column': used_column,
        'columns': columns,
        'total': total,
        'skipped': skipped,
        'counts': counts,
        'percents': percents,
        'top_words': top_words(by_label, order),
        'rows': rows_out,
        'note': note,
    })


if __name__ == '__main__':
    app.run(debug=True)