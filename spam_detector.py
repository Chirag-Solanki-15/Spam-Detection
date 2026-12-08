"""
Spam Message Detection - Beginner Mini Project
Libraries: NumPy, Pandas, Matplotlib, Seaborn, scikit-learn

Run:
    pip install -r requirements.txt
    python spam_detector.py

The included dataset is a small educational sample, not a production dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# 1. Find the project folder and load the CSV dataset
PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FILE = PROJECT_FOLDER / "data" / "sms_messages.csv"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)

# 2. Basic data cleaning
df = df.dropna(subset=["label", "message"])
df["label"] = df["label"].str.lower().str.strip()
df["message"] = df["message"].astype(str).str.strip()
df = df[df["label"].isin(["ham", "spam"])]
df = df[df["message"] != ""]

# 3. Use NumPy to create a simple message-length column
df["message_length"] = np.array([len(message) for message in df["message"]])

print("\n===== SPAM MESSAGE DETECTION =====")
print("\nFirst five rows:")
print(df.head())
print("\nDataset size:", df.shape[0], "messages")
print("\nMessages in each class:")
print(df["label"].value_counts())

# 4. Graph 1: number of spam and ham messages
sns.set_theme(style="whitegrid")
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="label", hue="label", legend=False)
plt.title("Number of Spam and Ham Messages")
plt.xlabel("Message type")
plt.ylabel("Number of messages")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "class_distribution.png", dpi=150)
plt.show()

# 5. Graph 2: message lengths by class
plt.figure(figsize=(7, 4))
sns.histplot(
    data=df, x="message_length", hue="label",
    bins=15, kde=True, element="step"
)
plt.title("Message Length Distribution")
plt.xlabel("Message length (characters)")
plt.ylabel("Number of messages")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "message_length_distribution.png", dpi=150)
plt.show()

# 6. Split messages into input (X) and target label (y)
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 7. Create a machine-learning pipeline:
# TF-IDF changes words into numeric features; Naive Bayes classifies them.
model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
    ("classifier", MultinomialNB())
])

# 8. Train the model using the training messages
model.fit(X_train, y_train)

# 9. Predict labels for messages the model did not train on
y_pred = model.predict(X_test)

# 10. Calculate evaluation scores
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)

print("\n===== MODEL EVALUATION =====")
print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision (spam): {precision:.2%}")
print(f"Recall (spam):    {recall:.2%}")
print(f"F1-score (spam):  {f1:.2%}")
print("\nDetailed classification report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 11. Graph 3: confusion matrix
labels = ["ham", "spam"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=labels, yticklabels=labels
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER / "confusion_matrix.png", dpi=150)
plt.show()

# 12. Save evaluation scores to a CSV file
scores = pd.DataFrame({
    "Metric": ["Accuracy", "Precision (spam)", "Recall (spam)", "F1-score (spam)"],
    "Score": [accuracy, precision, recall, f1]
})
scores.to_csv(OUTPUT_FOLDER / "evaluation_scores.csv", index=False)

# 13. Try a new message typed by the user
print("\n===== TRY YOUR OWN MESSAGE =====")
new_message = input("Enter a message to check (or press Enter to skip): ").strip()
if new_message:
    prediction = model.predict([new_message])[0]
    print("Prediction:", "SPAM" if prediction == "spam" else "HAM (not spam)")

print("\nFinished. Graphs and evaluation_scores.csv are saved in the outputs folder.")
