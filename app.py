from flask import Flask, render_template, request
import pickle
import sqlite3
app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
def init_db():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (message TEXT, result TEXT, spam_prob REAL, ham_prob REAL)''')
    conn.commit()
    conn.close()

init_db()
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message'].lower()
    transformed = vectorizer.transform([message])

    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed)[0]

    spam_prob = round(probability[1] * 100, 2)
    ham_prob = round(probability[0] * 100, 2)

    result = "Spam" if prediction == 1 else "Not Spam"

    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("INSERT INTO predictions VALUES (?, ?, ?, ?)",
          (message, result, spam_prob, ham_prob))
    conn.commit()
    conn.close() 

    return render_template("index.html",
                           prediction=result,
                           spam_prob=spam_prob,
                           ham_prob=ham_prob)

if __name__ == "__main__":
    app.run(debug=True)