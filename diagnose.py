"""
diagnose.py
------------
Inspects what the model is actually predicting on the test set vs what
really happened. Answers: is the model randomly guessing, or systematically
confusing specific classes (e.g. calling stop-losses "take-profits")?

Run AFTER train.py (needs test_predictions.csv).
"""

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

LABEL_NAMES = {0: "take_profit", 1: "timeout", 2: "stop_loss"}
# Note: these indices match model.py's output order, NOT the raw label
# column (-1/0/1). We remap the same way train.py does.
RAW_TO_IDX = {1: 0, 0: 1, -1: 2}


def main():
    df = pd.read_csv("test_predictions.csv")

    actual_idx = df["label"].map(RAW_TO_IDX)
    prob_cols = ["prob_take_profit", "prob_timeout", "prob_stop_loss"]
    predicted_idx = df[prob_cols].values.argmax(axis=1)  # model's most likely class per row

    print("=== Overall class distribution (what actually happened) ===")
    print(actual_idx.map(LABEL_NAMES).value_counts(normalize=True), "\n")

    print("=== What the model predicts most often (argmax, no threshold) ===")
    predicted_series = pd.Series(predicted_idx).map(LABEL_NAMES)
    print(predicted_series.value_counts(normalize=True), "\n")

    print("=== Confusion matrix (rows = actual, columns = predicted) ===")
    labels_order = [0, 1, 2]
    cm = confusion_matrix(actual_idx, predicted_idx, labels=labels_order)
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{LABEL_NAMES[i]}" for i in labels_order],
        columns=[f"pred_{LABEL_NAMES[i]}" for i in labels_order],
    )
    print(cm_df, "\n")

    print("=== Precision / Recall per class ===")
    print(classification_report(actual_idx, predicted_idx, target_names=[LABEL_NAMES[i] for i in labels_order]))

    print("=== Average confidence the model assigns when it's right vs wrong ===")
    df["predicted_idx"] = predicted_idx
    df["correct"] = (df["predicted_idx"] == actual_idx)
    df["max_confidence"] = df[prob_cols].max(axis=1)
    print(df.groupby("correct")["max_confidence"].mean())


if __name__ == "__main__":
    main()