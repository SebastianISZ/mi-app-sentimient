# Sentiment Analysis Web App (NLP)

Interactive web app that classifies English social media posts as **positive** or **negative** and explains which words drove each prediction. Built as the final project of a Data Analytics for Digital Marketing specialization, following the **CRISP-DM** methodology.

## Features

- **Exploratory data analysis**: class balance, text length distribution and the most frequent words per sentiment.
- **Model evaluation**: comparison of Logistic Regression, Naive Bayes and SVC, ROC curve (AUC ~0.87) and confusion matrix.
- **Live demo**: type any sentence and get the predicted sentiment, its probability and a word-level impact chart.

## Tech stack

Python · Streamlit · scikit-learn · NLTK · pandas · Altair

## Data and model

- Dataset: Sentiment140 (Stanford University), balanced sample of 200,000 tweets (50/50).
- Preprocessing: lowercasing, URL and mention removal, tokenization, stopword removal (keeping negations) and Porter stemming.
- Features: TF-IDF vectorizer.
- Model: Logistic Regression, F1-score above 80% on the test set.

## Screenshots

| Class balance | Model comparison |
|---|---|
| ![Class balance](imagenes_notebook/img_1.png) | ![Model comparison](imagenes_notebook/img_9.png) |

| ROC curve | Confusion matrix |
|---|---|
| ![ROC curve](imagenes_notebook/img_8.png) | ![Confusion matrix](imagenes_notebook/img_5.png) |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The trained model (`modelo_lr.pkl`) and vectorizer (`vectorizador.pkl`) are included, so no training is needed to run the demo.

## Author

Sebastián Isaza, Popayán, Colombia.
