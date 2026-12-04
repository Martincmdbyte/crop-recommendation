"""Crop recommendation, version 2.

This script re-runs the crop recommender with a fairer and more careful test
than the original notebook. It does five things:

1. Uses the SAME 80/20 split as the original notebook (random_state=42), so the
   version 2 numbers can be compared row for row with the original 92.05%.
2. Scales every input before the models see it. The original network received
   raw numbers, so potassium (up to 205) dominated pH (around 6.5).
3. Compares five model types with 5-fold cross-validation on the training rows
   only. The test rows are not touched until the best model has been chosen.
4. Reports top-1 accuracy AND top-4 accuracy, because the ESP32 shows four crops.
5. Runs everything twice: with the six ESP32 sensor inputs, and with rainfall
   added, to measure how much the missing rainfall reading costs.

Run it from the repository folder:
    python v2/study_v2.py

Results are written to v2/results/.
"""

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Draw charts to files, no window needed.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

REPO_FOLDER = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_FOLDER / "data" / "Project_data.csv"
RESULTS_FOLDER = REPO_FOLDER / "v2" / "results"

SIX_INPUTS = ["N", "P", "K", "temperature", "humidity", "ph"]  # What the ESP32 keypad takes.
WITH_RAINFALL = SIX_INPUTS + ["rainfall"]  # Present in the CSV, unused by the original model.

# One seed for everything. The original run did not fix the network's starting
# weights, so every retrain gave a slightly different score. Fixing the seed
# makes these numbers repeatable.
SEED = 42
FOLDS = 5
TOP_K = 4


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def load_data():
    data = pd.read_csv(DATA_PATH)
    encoder = LabelEncoder()
    y = encoder.fit_transform(data["label"])
    return data, y, encoder


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Each "make" function returns a fresh, untrained model. Making a fresh one for
# every fold matters: reusing a trained model would leak what it learned from
# one fold into the next.


def make_scikit_model(name):
    if name == "Random forest":
        # Trees split on one feature at a time, so they do not need scaling.
        return RandomForestClassifier(n_estimators=300, random_state=SEED)
    if name == "k-nearest neighbours":
        # Distances are meaningless without scaling: a 10-unit change in K would
        # count the same as a 10-unit change in pH.
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError(f"Unknown model: {name}")


def make_network(X_train, class_count):
    """The original 128-64-32 network, with two changes.

    1. A Normalization layer learns each input's mean and spread from the
       training rows and scales inputs inside the model. Because the scaling is
       part of the model, the ESP32 can keep sending raw sensor numbers.
    2. Early stopping (below, in train_network) keeps the weights from the
       epoch with the best validation loss instead of whatever epoch 100 gives.
    """
    scaler = tf.keras.layers.Normalization()
    scaler.adapt(X_train)  # Learns mean and variance from TRAINING rows only.

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),
        scaler,
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(class_count, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_network(X_train, y_train, class_count):
    set_seeds()
    model = make_network(X_train, class_count)
    stop_early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=20, restore_best_weights=True
    )
    # validation_split takes the LAST 20% of the training rows, just like the
    # original notebook. Those rows are still part of the training data, never
    # the test data.
    model.fit(X_train, y_train, epochs=300, batch_size=32, validation_split=0.2,
              callbacks=[stop_early], verbose=0)
    return model


MODEL_NAMES = ["Scaled network", "Random forest", "k-nearest neighbours",
               "Logistic regression", "Naive Bayes"]


def fit_and_score(name, X_train, y_train, X_eval, class_count):
    """Train one model and return its probability for every crop on X_eval."""
    if name == "Scaled network":
        model = train_network(X_train, y_train, class_count)
        return model.predict(X_eval, verbose=0), model
    model = make_scikit_model(name)
    model.fit(X_train, y_train)
    return model.predict_proba(X_eval), model


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def top_k_accuracy(probabilities, y_true, k):
    """Share of rows where the true crop is somewhere in the model's top k."""
    hits = 0
    for row, true_label in zip(probabilities, y_true):
        best_k = np.argsort(-row)[:k]
        if true_label in best_k:
            hits += 1
    return hits / len(y_true)


def score(probabilities, y_true):
    predicted = np.argmax(probabilities, axis=1)
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "macro_f1": f1_score(y_true, predicted, average="macro"),
        "top4_accuracy": top_k_accuracy(probabilities, y_true, TOP_K),
    }


def cross_validate(name, X_train, y_train, class_count):
    """5-fold cross-validation on the training rows only.

    One train/test split can be lucky or unlucky. Cross-validation trains five
    times, each time holding out a different fifth of the training rows, and
    averages the five scores. The spread (standard deviation) shows how stable
    the model is.
    """
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_scores = []
    for fold_train, fold_check in folds.split(X_train, y_train):
        probabilities, _ = fit_and_score(name, X_train[fold_train], y_train[fold_train],
                                         X_train[fold_check], class_count)
        fold_scores.append(score(probabilities, y_train[fold_check]))
    accuracies = [s["accuracy"] for s in fold_scores]
    top4 = [s["top4_accuracy"] for s in fold_scores]
    return {
        "cv_accuracy_mean": float(np.mean(accuracies)),
        "cv_accuracy_std": float(np.std(accuracies)),
        "cv_top4_mean": float(np.mean(top4)),
    }


# ---------------------------------------------------------------------------
# One full study for one feature list
# ---------------------------------------------------------------------------


def run_study(data, y, encoder, features, tag):
    X = data[features].to_numpy(dtype=np.float32)
    # Same split as the original notebook: not stratified, random_state=42.
    # Keeping it identical means the 440 test rows are the very same rows.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    class_count = len(encoder.classes_)

    rows = []
    test_probabilities = {}
    for name in MODEL_NAMES:
        print(f"[{tag}] cross-validating {name} ...")
        cv = cross_validate(name, X_train, y_train, class_count)
        # The test score is computed for every model so the table is complete,
        # but the model is CHOSEN by cross-validation score only (see below).
        probabilities, _ = fit_and_score(name, X_train, y_train, X_test, class_count)
        test_probabilities[name] = probabilities
        test = score(probabilities, y_test)
        rows.append({"inputs": tag, "model": name, **cv,
                     "test_accuracy": test["accuracy"],
                     "test_macro_f1": test["macro_f1"],
                     "test_top4_accuracy": test["top4_accuracy"]})

    table = pd.DataFrame(rows)
    # Pick the winner by cross-validation, not by test score. Choosing by test
    # score would quietly turn the test set into a second validation set.
    best = table.sort_values("cv_accuracy_mean", ascending=False).iloc[0]["model"]
    print(f"[{tag}] chosen by cross-validation: {best}")

    best_predicted = np.argmax(test_probabilities[best], axis=1)
    report = classification_report(y_test, best_predicted, target_names=encoder.classes_, digits=3)
    (RESULTS_FOLDER / f"report_{tag}.txt").write_text(
        f"Model chosen by {FOLDS}-fold cross-validation: {best}\n"
        f"Inputs: {', '.join(features)}\n"
        f"Same 440 test rows as the original notebook.\n\n{report}",
        encoding="utf-8",
    )
    save_confusion(y_test, best_predicted, encoder, f"{best} ({tag})", RESULTS_FOLDER / f"confusion_{tag}.png")
    return table, best


def save_confusion(y_true, y_pred, encoder, title, path):
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(encoder.classes_)), encoder.classes_, rotation=90)
    ax.set_yticks(range(len(encoder.classes_)), encoder.classes_)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                colour = "white" if matrix[i, j] > matrix.max() / 2 else "black"
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7, color=colour)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual (dataset label)")
    ax.set_title(f"Test confusion matrix: {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    set_seeds()
    data, y, encoder = load_data()

    table_six, best_six = run_study(data, y, encoder, SIX_INPUTS, "six_inputs")
    table_rain, best_rain = run_study(data, y, encoder, WITH_RAINFALL, "with_rainfall")

    table = pd.concat([table_six, table_rain], ignore_index=True)
    table.round(4).to_csv(RESULTS_FOLDER / "model_comparison.csv", index=False)
    (RESULTS_FOLDER / "chosen_models.json").write_text(
        json.dumps({"six_inputs": best_six, "with_rainfall": best_rain}, indent=2) + "\n",
        encoding="utf-8",
    )
    print()
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
