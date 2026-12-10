import sys 
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.preprocess import clean_text

model = joblib.load(ROOT / 'models' / 'sentiment_model.pkl')

samples = [ ("Great tablet, I love it and it works perfectly", "positive"),
    ("Best purchase this year, the battery lasts all day", "positive"),
    ("Excellent sound quality and very easy to set up", "positive"),
    ("My kids absolutely love it, worth every penny", "positive"),
    ("Fast delivery and the screen is gorgeous", "positive"),
    ("Terrible, waste of money. It doesn't work", "negative"),
    ("Stopped working after two days, very disappointed", "negative"),
    ("The battery dies in an hour and support was useless", "negative"),
    ("Overpriced and the screen cracked easily", "negative"),
    ("Do not buy this, it keeps freezing", "negative"),
    ("It is ok, does the job but nothing special", "neutral"),
    ("Average product, some good points and some bad", "neutral"),
    ("Not bad but not great either", "neutral"),
    ("Works fine for the price, I expected a bit more", "neutral"),
    ("Decent tablet, the speakers are weak though", "neutral"),
]

rows = []
for text, expected in samples:
    cleaned = clean_text(text)
    predicted = model.predict([cleaned])[0]
    conf = ''
    if hasattr(model, 'predict_proba'):
        conf = round(float(model.predict_proba([cleaned])[0].max()) * 100, 1)
    rows.append({'review': text, 'expected': expected, 'predicted': predicted,
                'confidence_%': conf, 'correct': expected == predicted})
    
result = pd.DataFrame(rows)
print(result.to_string(index=False))
print('\nCorrect:', int(result['correct'].sum()), '/', len(result))
print(result.groupby('expected')['correct'].mean().round(2))

(ROOT / 'reports').mkdir(exist_ok=True)
result.to_csv(ROOT / 'reports' / 'manual_test_results.csv', index=False)