# Step-by-Step Code Explanation

1. **Import libraries:** NumPy and Pandas handle arrays and tabular data. Matplotlib and Seaborn create graphs. Scikit-learn provides text vectorization, the model, splitting, and evaluation tools.
2. **Load the CSV:** `pd.read_csv()` reads `data/sms_messages.csv` into a DataFrame.
3. **Clean the data:** Empty rows are removed, labels are standardized, and only `ham` or `spam` rows are kept.
4. **Create message length:** NumPy creates an array of character counts. The new column helps compare message lengths.
5. **Explore the dataset:** `head()` shows sample rows and `value_counts()` counts spam and ham messages.
6. **Draw graphs:** Seaborn creates a class-count chart and message-length distribution. Graphs are saved in `outputs`.
7. **Split the data:** `train_test_split()` uses 75% for training and 25% for testing. `stratify=y` keeps class proportions similar.
8. **Convert text into numbers:** `TfidfVectorizer` represents words by TF-IDF weights. Machine-learning models need numeric input.
9. **Train Naive Bayes:** `MultinomialNB` learns which word patterns are associated with spam or ham. A Pipeline connects vectorization and classification.
10. **Evaluate:** The model predicts the test messages. Accuracy, precision, recall and F1-score summarize the results.
11. **Draw the confusion matrix:** The heatmap compares actual labels with predictions. Correct predictions appear on the diagonal.
12. **Save results and test a message:** Scores are saved to CSV, and the program lets the user enter a new message.
