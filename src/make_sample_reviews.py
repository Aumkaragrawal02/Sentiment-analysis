"""Build data/sample_reviews_500.csv: a 500-review demo file taken from the TEST split."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

cleaned = pd.read_csv(DATA / 'cleaned_reviews.csv')
test = pd.read_csv(DATA / 'test.csv')

# keep only reviews the model never saw during training
pool = cleaned[cleaned['clean_text'].isin(set(test['clean_text']))]

parts = []
for label, n in [('positive', 300), ('neutral', 100), ('negative', 100)]:
    group = pool[pool['sentiment'] == label]
    parts.append(group.sample(n=min(n, len(group)), random_state=42))

sample = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
out = pd.DataFrame({
    'review_id': range(1, len(sample) + 1),
    'review_title': sample['title'].fillna(''),
    'review_text': sample['text'],
    'rating': sample['rating'],
})
out.to_csv(DATA / 'sample_reviews_500.csv', index=False)
print(len(out), 'reviews saved to', DATA / 'sample_reviews_500.csv')
print(sample['sentiment'].value_counts())