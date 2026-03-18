import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("all_emails_merged.csv")

keep_cols = ["text", "is_phishing", "source"]
for col in keep_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df = df[keep_cols].copy()
df["text"] = df["text"].fillna("").astype(str)
df["source"] = df["source"].fillna("unknown").astype(str)
df["is_phishing"] = df["is_phishing"].astype(int)

df["text"] = df["text"].str.replace(r',\s*[01]\s*$', '', regex=True)
df["text"] = df["text"].str.replace(r"\\r\\n", " ", regex=True)
df["text"] = df["text"].str.replace(r"\\n", " ", regex=True)
df["text"] = df["text"].str.replace(r"\\t", " ", regex=True)
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()

df = df[df["text"] != ""].reset_index(drop=True)

print("\nLoaded dataset successfully.")
print(f"Total emails: {len(df)}")
print("\nClass balance:")
print(df["is_phishing"].value_counts().rename(index={0: "Legitimate", 1: "Phishing"}))
print("\nEmail source breakdown:")
print(df["source"].value_counts())


train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["is_phishing"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["is_phishing"]
)

print("\nData split completed.")
print(f"Training set:   {train_df.shape[0]} emails")
print(f"Validation set: {val_df.shape[0]} emails")
print(f"Test set:       {test_df.shape[0]} emails")

X_train = train_df["text"]
y_train = train_df["is_phishing"]

X_val = val_df["text"]
y_val = val_df["is_phishing"]

X_test = test_df["text"]
y_test = test_df["is_phishing"]


tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=50000,
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print("\nText vectorization completed.")
print(f"Training matrix:   {X_train_tfidf.shape}")
print(f"Validation matrix: {X_val_tfidf.shape}")
print(f"Test matrix:       {X_test_tfidf.shape}")


candidate_C = [0.1, 0.5, 1.0, 2.0, 5.0]
results = []

best_model = None
best_C = None
best_val_f1 = -1

for C in candidate_C:
    model = LogisticRegression(
        C=C,
        max_iter=3000,
        class_weight="balanced",
        solver="liblinear"
    )
    model.fit(X_train_tfidf, y_train)
    val_pred = model.predict(X_val_tfidf)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    results.append({
        "C": C,
        "Validation Accuracy": accuracy_score(y_val, val_pred),
        "Validation Precision": precision_score(y_val, val_pred, zero_division=0),
        "Validation Recall": recall_score(y_val, val_pred, zero_division=0),
        "Validation F1": val_f1
    })

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_C = C
        best_model = model

results_df = pd.DataFrame(results)

print("\nValidation results for different C values:")
print(results_df.to_string(index=False))
print(f"\nBest setting selected from validation set: C = {best_C}")


val_pred = best_model.predict(X_val_tfidf)
test_pred = best_model.predict(X_test_tfidf)

def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0)
    }

def print_metric_block(title, metrics_dict):
    print(f"\n{title}")
    print("-" * len(title))
    for k, v in metrics_dict.items():
        print(f"{k:<10}: {v:.4f}")

val_metrics = get_metrics(y_val, val_pred)
test_metrics = get_metrics(y_test, test_pred)

print_metric_block("Performance on the validation set", val_metrics)
print_metric_block("Performance on the test set", test_metrics)

print("\nDetailed classification report for the test set:")
print(classification_report(y_test, test_pred, digits=4, zero_division=0))

cm = confusion_matrix(y_test, test_pred)
print("\nConfusion matrix on the test set:")
print(cm)


test_eval_df = test_df.copy()
test_eval_df["pred"] = test_pred

source_rows = []
for s in sorted(test_eval_df["source"].unique()):
    sub = test_eval_df[test_eval_df["source"] == s]
    m = get_metrics(sub["is_phishing"], sub["pred"])
    source_rows.append({
        "Source": s,
        **m
    })

source_metrics_df = pd.DataFrame(source_rows)

print("\nHow the model performed on different email sources:")
print(source_metrics_df.to_string(index=False))


joblib.dump(tfidf, "tfidf_vectorizer_70_15_15.joblib")
joblib.dump(best_model, "logreg_tfidf_70_15_15.joblib")
results_df.to_csv("validation_tuning_results.csv", index=False)
source_metrics_df.to_csv("test_source_metrics.csv", index=False)


sns.set(style="whitegrid")

# Chart 1
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, split_name, split_df in zip(
    axes,
    ["Training set", "Validation set", "Test set"],
    [train_df, val_df, test_df]
):
    counts = split_df["is_phishing"].value_counts().sort_index()
    ax.bar(["Legitimate", "Phishing"], counts.values, color=["steelblue", "tomato"])
    ax.set_title(f"Class balance in the {split_name.lower()}")
    ax.set_ylabel("Number of emails")

plt.tight_layout()
plt.show()


metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
val_values = [val_metrics[m] for m in metric_names]
test_values = [test_metrics[m] for m in metric_names]

x = np.arange(len(metric_names))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, val_values, width, label="Validation", color="skyblue")
plt.bar(x + width/2, test_values, width, label="Test", color="orange")
plt.xticks(x, metric_names)
plt.ylim(0, 1.05)
plt.title("Validation and test performance")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.show()


plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted legitimate", "Predicted phishing"],
    yticklabels=["Actual legitimate", "Actual phishing"]
)
plt.title("Confusion matrix on the test set")
plt.tight_layout()
plt.show()


plt.figure(figsize=(6, 4))
plt.bar(source_metrics_df["Source"], source_metrics_df["F1-score"], color=["purple", "green"][:len(source_metrics_df)])
plt.ylim(0, 1.05)
plt.title("F1-score by email source")
plt.ylabel("F1-score")
plt.tight_layout()
plt.show()

print("\nFinished.")
print("Saved files:")
print("  - tfidf_vectorizer_70_15_15.joblib")
print("  - logreg_tfidf_70_15_15.joblib")
print("  - validation_tuning_results.csv")
print("  - test_source_metrics.csv")
