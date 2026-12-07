# Spam-Detection
# Spam Message Detection (Beginner Mini Project)

## Objective
Build a beginner-friendly machine-learning program that predicts whether an SMS-like message is spam or ham (not spam).

## Libraries used
- NumPy: creates the message-length array and supports numerical work.
- Pandas: loads, cleans, explores, and saves tabular data.
- Matplotlib: displays and saves plots.
- Seaborn: creates statistical plots and a confusion-matrix heatmap.
- scikit-learn: splits data, converts text to TF-IDF features, trains Naive Bayes, and evaluates predictions.

## Files
- `spam_detector.py` — complete program
- `data/sms_messages.csv` — included educational sample dataset
- `requirements.txt` — required Python packages
- `PROJECT_REPORT.pdf` — project report
- `outputs/` — graphs and evaluation scores generated when the program runs

## How to run (Windows)
1. Install Python 3 from https://www.python.org/ if it is not installed.
2. Open Command Prompt in this project folder.
3. Install packages:
   `python -m pip install -r requirements.txt`
4. Run:
   `python spam_detector.py`
5. View the three graphs. Type a test message when prompted, or press Enter to skip.

If `python` does not work on your computer, try `py` instead.

## How the model works
1. `TfidfVectorizer` converts text into numeric word features.
2. `MultinomialNB` learns patterns from labelled training messages.
3. The trained pipeline predicts spam or ham for unseen test messages.
4. Accuracy, precision, recall, F1-score, and a confusion matrix summarize performance.

## Important limitation
The included CSV is a small, manually prepared educational sample. High or low scores on this dataset do not prove real-world performance. For a stronger project, replace it with a larger, properly licensed SMS spam dataset and evaluate it on a held-out test set. Do not use this toy model as a security filter for real messages.
