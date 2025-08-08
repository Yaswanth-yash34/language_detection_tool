# model.py

import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data_file = 'data.csv'
user_file = 'user_feedback.csv'
model_file = 'model.pkl'

vectorizer = CountVectorizer()

def load_data():
    df1 = pd.read_csv(data_file)
    if os.path.exists(user_file):
        df2 = pd.read_csv(user_file)
        df = pd.concat([df1, df2], ignore_index=True)
    else:
        df = df1
    return df

def train_model():
    df = load_data()
    X = vectorizer.fit_transform(df['text'])
    y = df['language']
    model = MultinomialNB()
    model.fit(X, y)
    joblib.dump((model, vectorizer), model_file)

def predict_language(text):
    if not os.path.exists(model_file):
        train_model()
    model, vectorizer = joblib.load(model_file)
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    return prediction
