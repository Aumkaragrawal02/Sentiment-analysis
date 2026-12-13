# Customer Sentiment Analysis

A web application that classifies Amazon electronics product reviews as **positive**, **neutral** or **negative**, shows *why* the model decided, and can analyze hundreds of reviews at once.

**Live demo:** https://sentiment-analysis-7uqi.onrender.com

*The free hosting may take up to a minute to wake up on the first visit.*

![Single review result](images/app_screenshot.png)

![Batch analysis](images/batch_screenshot.png)

## Features
- Classifies a review and shows scores for all three classes in an animated gauge and bars
- Word highlighting: green words support the prediction, red words push against it
- One-click sample reviews for quick testing
- Batch analysis: upload a CSV (drag and drop) or paste many reviews to get a summary, a donut chart, the words that stand out in each group, filters by sentiment, and a downloadable results file

## Dataset
Two public Amazon consumer-review files (Amazon electronics such as Fire tablets, Kindle, Echo and Fire TV products).

| Item | Value |
|---|---|
| File 1 | 1,597 rows |
| File 2 | 34,660 rows |
| After removing missing ratings and duplicates | 34,852 unique reviews |
| Positive (4-5 stars) | 32,455 |
| Neutral (3 stars) | 1,539 |
| Negative (1-2 stars) | 858 |
| Train / test split | 27,881 / 6,971 (stratified, 80/20) |

Labels come from the star rating: 1-2 negative, 3 neutral, 4-5 positive.

## Method
1. Remove rows with no rating or text, drop duplicate reviews and reviews with conflicting ratings
2. Join the review title and text, lowercase, strip HTML and URLs, remove star-rating phrases (to prevent label leakage), expand negations, remove stop words (keeping "not", "no", "nor", "never"), lemmatize
3. TF-IDF features (unigrams and bigrams, 5,000 features)
4. Compare four models with 5-fold stratified cross-validation scored by macro F1, then tune the best one with grid search
5. Save the full pipeline (TF-IDF + model) as one file

## Results

Cross-validation on the training set (macro F1):

| Model | Macro F1 |
|---|---|
| **Linear SVM** | **0.576** |
| Logistic Regression | 0.555 |
| Complement Naive Bayes | 0.524 |
| Multinomial Naive Bayes | 0.338 |

Test set, tuned Linear SVM (accuracy 0.93, macro F1 0.61):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Positive | 0.97 | 0.97 | 0.97 |
| Neutral | 0.35 | 0.34 | 0.35 |
| Negative | 0.54 | 0.49 | 0.52 |

Adding the second dataset improved macro F1 from 0.50 to 0.61, and the neutral F1 from 0.10 to 0.35.

Accuracy alone is misleading here because 93% of the reviews are positive, so the project uses macro F1 and class weights.

## Limitations
- Trained on Amazon electronics reviews, so it may work less well on other products or domains
- Neutral reviews are the hardest class: they often mix praise and complaints. On a demo file with 20% neutral and 20% negative reviews (by star rating), the model finds fewer of them than exist
- Sarcasm and strongly emotional text can be misclassified, usually with low confidence
- The percentages shown in the app come from the SVM's decision scores. They show relative strength and are not calibrated probabilities
- Word highlighting shows patterns learned from the data, not an understanding of language
- Batch analysis accepts files up to 2 MB and analyzes the first 5,000 reviews
- English only

## Project structure
```
Customer Sentiment Analysis/
├── app/
│   ├── app.py               Flask backend
│   ├── static/
│   │   └── style.css        Shared styles
│   └── templates/
│       ├── index.html       Single-review page
│       └── batch.html       Many-reviews page
├── data/                    Raw, cleaned, train, test and demo CSV files
├── images/                  Charts and screenshots
├── models/                  Saved model pipeline
├── notebooks/
│   ├── review_analysis.ipynb    Cleaning, labelling, split
│   ├── review_visuals.ipynb     Charts and feature importance
│   └── model_training.ipynb     Model comparison and training
├── reports/                 Result tables
├── src/
│   ├── preprocess.py            Text cleaning used by notebooks and app
│   └── make_sample_reviews.py   Builds the 500-review demo file
├── tests/                   Automated tests
├── requirements.txt
├── requirements-deploy.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
python app/app.py
```
Open http://127.0.0.1:5000 (single review) or http://127.0.0.1:5000/batch (many reviews).

To retrain, run the notebooks in order: `review_analysis`, `review_visuals`, `model_training`.
To build the demo file: `python src/make_sample_reviews.py` (creates `data/sample_reviews_500.csv`).

## Tests
```bash
python -m pytest tests -v
```
25 automated tests cover the text cleaning, the prediction route and the batch analysis.

## Tools
Python, pandas, NLTK, scikit-learn, Flask, Matplotlib

## Author
Aumkar Agrawal