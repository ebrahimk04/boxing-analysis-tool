"""
Trains the punch classifier on boxingvi_features.csv (from
prepare_boxingvi_data.py) and saves it to punch_classifier.pkl.

Evaluation holds out whole source videos instead of random clips. Clips from
the same video look alike, so a random split would leak and inflate the score.

Setup:
    pip install scikit-learn pandas

Run:
    python train_classifier.py
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix
import pickle

FEATURES = ["min_elbow_angle", "max_elbow_angle", "lateral_travel", "vertical_travel", "path_curvature", "num_frames"]
CSV_PATH = "boxingvi_features.csv"
MODEL_OUT = "punch_classifier.pkl"


def make_model():
    # balanced weights since Cross has 4x+ more clips than Rear Hook
    return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")


def cross_validate(df, n_splits=5):
    """Grouped CV: each fold holds out whole videos, and every clip gets
    scored exactly once. A single split is too noisy with only 9 videos."""
    X, y, groups = df[FEATURES], df["punch_class"], df["source_file"]
    gkf = GroupKFold(n_splits=n_splits)

    all_true, all_pred = [], []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        clf = make_model()
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred = clf.predict(X.iloc[test_idx])
        y_true = y.iloc[test_idx]

        fold_acc = (y_pred == y_true.values).mean()
        held_out = sorted(groups.iloc[test_idx].unique())
        print(f"  Fold {fold + 1}: held out {held_out}, accuracy={fold_acc:.2f}")

        all_true.extend(y_true)
        all_pred.extend(y_pred)

    return all_true, all_pred


def main():
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} labeled punches\n")

    print("Cross-validating across held-out videos:")
    y_true, y_pred = cross_validate(df)

    print("\nClassification report (every clip evaluated once, never on a video it trained on):")
    print(classification_report(y_true, y_pred))

    print("Confusion matrix (rows = actual, columns = predicted):")
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels))

    # final model trains on everything, CV already gave the honest score
    final_model = make_model()
    final_model.fit(df[FEATURES], df["punch_class"])

    print("\nFeature importance (what the model relies on most):")
    print(pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=False))

    with open(MODEL_OUT, "wb") as f:
        pickle.dump(final_model, f)
    print(f"\nSaved final model (trained on all {len(df)} clips) to {MODEL_OUT}")


if __name__ == "__main__":
    main()
