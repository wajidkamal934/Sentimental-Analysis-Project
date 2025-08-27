from flask import Flask, render_template, request, redirect, url_for, session, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import os
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.urandom(24)

# OpenAI client setup
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load BiLSTM model and tokenizer
model = load_model('bilstm_model.h5')
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

max_seq_length = 50

# Database initialization
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def preprocess(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_seq_length, padding='post')
    return padded

def chatgpt_sentiment(text):
    prompt = f"Determine if the sentiment of the following text is Positive or Negative. Text: {text}"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50
    )
    answer = response.choices[0].message.content.strip()
    # Normalize answer to "Positive" or "Negative"
    if "positive" in answer.lower():
        return "Positive"
    elif "negative" in answer.lower():
        return "Negative"
    else:
        return "Unknown"

@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('index'))

@app.route('/index', methods=['GET', 'POST'])
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    bilstm_prediction = None
    chatgpt_prediction = None

    if request.method == 'POST':
        user_input = request.form.get('text', '').strip()
        if user_input:
            # BiLSTM prediction
            processed = preprocess(user_input)
            pred_prob = model.predict(processed)[0][0]
            sentiment = "Positive" if pred_prob > 0.5 else "Negative"
            bilstm_prediction = {
                'sentiment': sentiment,
                'confidence': round(float(pred_prob), 4),
                'text': user_input
            }

            # ChatGPT prediction
            chatgpt_prediction = chatgpt_sentiment(user_input)

    return render_template('index.html',
                           bilstm_prediction=bilstm_prediction,
                           chatgpt_prediction=chatgpt_prediction,
                           username=session.get('username'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            flash("Please fill out both fields.")
            return render_template('signup.html')
        hashed_pw = generate_password_hash(password)
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_pw))
            conn.commit()
            conn.close()
            flash("Signup successful! Please log in.")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username already exists. Please choose a different one.")
            return render_template('signup.html')
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            flash("Please fill out both fields.")
            return render_template('login.html')
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("SELECT id, password FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user[1], password):
            session['user_id'] = user[0]
            session['username'] = username
            return redirect(url_for('index'))
        else:
            flash("Invalid username or password.")
            return render_template('login.html')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
