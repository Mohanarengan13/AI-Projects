
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = {
    'text': [
        'Win money now',
        'Hello friend how are you',
        'Claim your free prize',
        'Let us meet tomorrow',
        'Congratulations you won lottery',
        'Are you coming to class',
        'Free entry in a contest',
        'Call me later',
        'You won a cash prize',
        'Let’s study together'
    ],
    'label': ['spam','ham','spam','ham','spam','ham','spam','ham','spam','ham']
}

df = pd.DataFrame(data)

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))

msg = ["You have won a free lottery ticket"]
msg_vec = vectorizer.transform(msg)
print("Prediction:", model.predict(msg_vec)[0])