
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Mengambil dataset
url = "https://raw.githubusercontent.com/deepasharma06/Data-607/main/spam_ham_dataset.csv"
df = pd.read_csv(url)

# Preprocessing data
data = df[['label', 'text', 'label_num']].copy()
data = data.dropna(subset=['label', 'text', 'label_num'])

data['label'] = data['label'].astype(str).str.strip().str.lower()
data['text'] = data['text'].astype(str).str.strip().str.lower()
data['label_num'] = pd.to_numeric(data['label_num'], errors='coerce')

data = data.dropna(subset=['label_num']).copy()
data['label_num'] = data['label_num'].astype(int)
data = data[data['label'].isin(['ham', 'spam'])].copy()
data = data.drop_duplicates(subset=['label', 'text']).reset_index(drop=True)

# Membagi data training dan testing
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Membuat model Logistic Regression
model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# Training model
model.fit(X_train, y_train)

# Evaluasi model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=['ham', 'spam']))

# Menyimpan model
joblib.dump(model, 'model_email_spam_logreg.joblib')
print("Model berhasil disimpan!")
