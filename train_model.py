import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Sample dataset (since you may not have CSV yet)
data = {
    'message': [
        'Congratulations you won a lottery',
        'Claim your free prize now',
        'Hey are we meeting today?',
        'Let us have lunch tomorrow',
        'Win cash now click here',
        'Call me when you are free'
    ],
    'label': [1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully!")