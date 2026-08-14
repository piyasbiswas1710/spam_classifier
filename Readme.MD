# 📩 Email/SMS Spam Classifier

A machine learning web app that classifies text messages as **Spam** or **Not Spam**, built with Naive Bayes and deployed with Streamlit.

🔗 **Live app:** https://spamclassifier-csuscbkkmkduw2meewhxoj.streamlit.app/

---

## Overview

This project uses the [SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,572 messages) to build a binary text classifier. The focus was on understanding **Naive Bayes** deeply — comparing its three main variants, tuning hyperparameters, and making a deliberate precision/recall trade-off rather than optimizing blindly for accuracy.

## Dataset

- 5,572 SMS messages, labeled `ham` (4,825) or `spam` (747)
- Imbalanced (~87% ham / 13% spam) — accuracy alone is misleading, so precision, recall, and F1 were used for evaluation
- Duplicates removed during cleaning

## Pipeline

1. **Data cleaning** — dropped irrelevant columns, removed duplicates
2. **EDA** — analyzed class balance, message length, and word frequency differences between spam and ham
3. **Text preprocessing** — lowercasing, tokenization, stopword removal, punctuation removal, stemming (Porter Stemmer)
4. **Feature extraction** — compared `CountVectorizer` vs `TfidfVectorizer`
5. **Modeling** — compared all three Naive Bayes variants:
   - `GaussianNB`
   - `MultinomialNB`
   - `BernoulliNB`
6. **Evaluation** — 5-fold stratified cross-validation, plus alpha (Laplace smoothing) tuning via `GridSearchCV`
7. **Deployment** — Streamlit web app, model/vectorizer persisted with `pickle`

## Results

Naive Bayes performance varies significantly by variant, since each assumes a different distribution over the input features:

| Vectorizer | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TF-IDF | GaussianNB | 0.844 | 0.441 | 0.855 | 0.581 |
| CountVectorizer | GaussianNB | 0.869 | 0.490 | 0.876 | 0.628 |
| CountVectorizer | BernoulliNB | 0.969 | 0.964 | 0.781 | 0.863 |
| CountVectorizer | MultinomialNB | 0.975 | 0.883 | 0.923 | 0.903 |
| TF-IDF | MultinomialNB | 0.977 | 0.993 | 0.822 | 0.899 |
| **TF-IDF** | **BernoulliNB** | **0.982** | **0.975** | **0.882** | **0.926** |

**Final model: TF-IDF + BernoulliNB (alpha = 0.1)**

After tuning smoothing with `GridSearchCV`, the final model achieved (5-fold CV):

- **Precision: 0.990**
- **Recall: 0.890**
- **F1: 0.937**
- **Accuracy: 0.985**

### Why BernoulliNB over MultinomialNB?

MultinomialNB had marginally higher precision, but BernoulliNB caught noticeably more spam (higher recall) while still keeping precision above 97% — meaning very few real messages are ever misflagged. In a spam filter, false positives (real messages marked as spam) are costlier than false negatives (spam that slips through), so precision was prioritized — but not to the point of sacrificing too much recall. BernoulliNB offered the better balance.

## Tech Stack

- Python, scikit-learn, NLTK, pandas
- Streamlit (web app)

## Run Locally

```bash
git clone https://github.com/piyasbiswas1710/spam_classifier
cd sms-spam-classifier
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit app
├── model.pkl            # Trained BernoulliNB model
├── vectorizer.pkl        # Fitted TF-IDF vectorizer
├── requirements.txt      # Python dependencies
├── nltk.txt              # NLTK data for Streamlit Cloud
└── README.md
```

## Future Improvements

- Try non-Naive Bayes models (Logistic Regression, SVM) for comparison
