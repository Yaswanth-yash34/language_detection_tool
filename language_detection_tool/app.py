# app.py

from flask import Flask, render_template, request
import pandas as pd
import os
from model import predict_language, train_model, user_file

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    message = None

    if request.method == 'POST':
        sentence = request.form['sentence'].strip()

        if not sentence:
            message = "Please enter a sentence."
        else:
            try:
                prediction = predict_language(sentence)
                # Check if this was in the dataset
                df_combined = pd.read_csv(user_file) if os.path.exists(user_file) else pd.DataFrame(columns=['text', 'language'])
                if sentence not in df_combined['text'].values:
                    # Show user input form
                    return render_template('index.html', sentence=sentence, predicted=None, ask_input=True)
            except Exception as e:
                message = str(e)

    return render_template('index.html', sentence=None, predicted=prediction, message=message)

@app.route('/submit', methods=['POST'])
def submit():
    sentence = request.form['sentence']
    correct_language = request.form['correct_language'].strip()

    if correct_language:
        new_data = pd.DataFrame([[sentence, correct_language]], columns=['text', 'language'])
        if os.path.exists(user_file):
            existing_data = pd.read_csv(user_file)
            updated_data = pd.concat([existing_data, new_data], ignore_index=True)
        else:
            updated_data = new_data
        updated_data.to_csv(user_file, index=False)

    return render_template('index.html', sentence=sentence, predicted=correct_language, ask_input=False)

if __name__ == '__main__':
    app.run(debug=True)
