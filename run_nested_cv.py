#!/usr/bin/env python3
"""Nested cross-validation for the QM640 AI incident-theme classification study.

Input: data/included_270.csv
Output: outputs/nested_cv_results.xlsx and outputs/metrics_summary.csv

The outer loop estimates generalisation within this labelled dataset. The inner
loop selects TF-IDF/model hyperparameters using macro-F1. This is exploratory
research, not a production model or an external validation study.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 640
OUTER_SPLITS = 3
OUTER_REPEATS = 5
INNER_SPLITS = 2

REQUIRED_COLUMNS = {"ID", "Title", "Description", "Primary_Theme"}


def build_pipeline(estimator):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            stop_words="english",
            sublinear_tf=True,
            max_features=20_000,
            norm="l2",
        )),
        ("clf", estimator),
    ])


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    data = df.copy()
    data["ID"] = data["ID"].astype(str)
    data["Title"] = data["Title"].fillna("").astype(str)
    data["Description"] = data["Description"].fillna("").astype(str)
    data["Primary_Theme"] = data["Primary_Theme"].astype(str).str.strip()
    data = data[data["Primary_Theme"].ne("")].reset_index(drop=True)

    if data["ID"].duplicated().any():
        dupes = data.loc[data["ID"].duplicated(), "ID"].tolist()[:10]
        raise ValueError(f"Duplicate record IDs found (first 10): {dupes}")
    if (data["Title"].str.strip() + data["Description"].str.strip()).str.len().eq(0).any():
        raise ValueError("At least one row has both Title and Description blank.")
    if data["Primary_Theme"].nunique() < 2:
        raise ValueError("At least two target classes are required.")
    if data["Primary_Theme"].value_counts().min() < OUTER_SPLITS:
        raise ValueError("Each class needs at least 3 records for 3-fold stratification.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/included_270.csv", help="Input labelled CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for result files")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = validate_data(pd.read_csv(input_path))

    X = (df["Title"].str.strip() + " " + df["Description"].str.strip()).str.strip()
    y = df["Primary_Theme"]
    labels = sorted(y.unique())

    model_specs = {
        "Logistic Regression": (
            build_pipeline(LogisticRegression(
                max_iter=5000, class_weight="balanced", solver="lbfgs"
            )),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2],
                "clf__C": [0.1, 1.0, 10.0],
            },
        ),
        "Linear SVM": (
            build_pipeline(LinearSVC(class_weight="balanced")),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2],
                "clf__C": [0.1, 1.0, 10.0],
            },
        ),
    }

    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=args.seed,
    )
    outer_splits = list(outer_cv.split(X, y))

    fold_rows, tuning_rows, prediction_rows = [], [], []
    repeat_rows, class_rows = [], []

    # A fold-specific majority classifier is fitted only on that fold's training data.
    for repeat_idx in range(OUTER_REPEATS):
        repeat_predictions = {
            "Majority baseline": np.empty(len(y), dtype=object),
            **{name: np.empty(len(y), dtype=object) for name in model_specs},
        }

        for fold_idx in range(OUTER_SPLITS):
            split_idx = repeat_idx * OUTER_SPLITS + fold_idx
            train_idx, test_idx = outer_splits[split_idx]
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            baseline = DummyClassifier(strategy="most_frequent")
            baseline.fit(X_train.to_frame(name="text"), y_train)
            baseline_pred = baseline.predict(X_test.to_frame(name="text"))
            repeat_predictions["Majority baseline"][test_idx] = baseline_pred

            for model_name, (pipeline, param_grid) in model_specs.items():
                inner_cv = StratifiedKFold(
                    n_splits=INNER_SPLITS,
                    shuffle=True,
                    random_state=args.seed + repeat_idx * 100 + fold_idx,
                )
                search = GridSearchCV(
                    estimator=pipeline,
                    param_grid=param_grid,
                    scoring="f1_macro",
                    cv=inner_cv,
                    refit=True,
                    n_jobs=-1,
                    error_score="raise",
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    search.fit(X_train, y_train)
                pred = search.best_estimator_.predict(X_test)
                repeat_predictions[model_name][test_idx] = pred
                tuning_rows.append({
                    "Model": model_name,
                    "Repeat": repeat_idx + 1,
                    "Outer fold": fold_idx + 1,
                    "Best inner macro-F1": search.best_score_,
                    "Best parameters": str(search.best_params_),
                })

        # Each repeat has one out-of-fold prediction for every record.
        for model_name, pred in repeat_predictions.items():
            acc = accuracy_score(y, pred)
            macro = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
            weighted = f1_score(y, pred, labels=labels, average="weighted", zero_division=0)
            repeat_rows.append({
                "Model": model_name, "Repeat": repeat_idx + 1,
                "Accuracy": acc, "Macro-F1": macro, "Weighted-F1": weighted,
            })
            precision, recall, f1, support = precision_recall_fscore_support(
                y, pred, labels=labels, zero_division=0
            )
            for label, p, r, f, n in zip(labels, precision, recall, f1, support):
                class_rows.append({
                    "Model": model_name, "Repeat": repeat_idx + 1,
                    "Theme": label, "Precision": p, "Recall": r,
                    "F1": f, "Support": n,
                })
            for i, (record_id, actual, predicted) in enumerate(zip(df["ID"], y, pred)):
                prediction_rows.append({
                    "Model": model_name, "Repeat": repeat_idx + 1,
                    "ID": record_id, "Actual theme": actual,
                    "Predicted theme": predicted,
                    "Correct": bool(actual == predicted),
                })

    repeat_df = pd.DataFrame(repeat_rows)
    summary_df = repeat_df.groupby("Model", as_index=False).agg(
        **{
            "Accuracy mean": ("Accuracy", "mean"),
            "Accuracy SD across repeats": ("Accuracy", "std"),
            "Macro-F1 mean": ("Macro-F1", "mean"),
            "Macro-F1 SD across repeats": ("Macro-F1", "std"),
            "Weighted-F1 mean": ("Weighted-F1", "mean"),
            "Weighted-F1 SD across repeats": ("Weighted-F1", "std"),
        }
    )
    class_df = pd.DataFrame(class_rows).groupby(
        ["Model", "Theme"], as_index=False
    ).agg(
        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        F1=("F1", "mean"),
        Support=("Support", "first"),
    )
    predictions_df = pd.DataFrame(prediction_rows)
    tuning_df = pd.DataFrame(tuning_rows)

    # Persist fold-level metrics for transparency; the repeat-level scores above
    # are calculated from pooled out-of-fold predictions for each repeat.
    for row in repeat_rows:
        fold_rows.append(row.copy())

    xlsx_path = output_dir / "nested_cv_results.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Model Summary", index=False)
        repeat_df.to_excel(writer, sheet_name="Repeat Metrics", index=False)
        class_df.to_excel(writer, sheet_name="Class Metrics", index=False)
        predictions_df.to_excel(writer, sheet_name="OOF Predictions", index=False)
        tuning_df.to_excel(writer, sheet_name="Tuning Choices", index=False)
        pd.DataFrame({
            "Item": ["Records", "Unique IDs", "Classes", "Minimum class support",
                     "Maximum class support", "Outer design", "Inner design",
                     "Features", "Caveat"],
            "Value": [len(df), df["ID"].nunique(), y.nunique(), int(y.value_counts().min()),
                      int(y.value_counts().max()), "3-fold stratified CV x 5 repeats",
                      "2-fold stratified CV within each outer training fold",
                      "Title + Description; word TF-IDF unigrams/bigrams",
                      "No independent external test set; results are exploratory."],
        }).to_excel(writer, sheet_name="Method and Audit", index=False)

    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    class_df.to_csv(output_dir / "class_metrics.csv", index=False)
    print(f"Input records: {len(df)} | classes: {y.nunique()} | seed: {args.seed}")
    print(summary_df.to_string(index=False))
    print(f"\nSaved results: {xlsx_path.resolve()}")


if __name__ == "__main__":
    main()
