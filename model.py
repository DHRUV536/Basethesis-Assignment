import json
import joblib
import pandas as pd
import m2cgen as m2c
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix


FEATURE_COLUMNS = [
    "totalScrollDistance",
    "scrollEventCount",
    "scrollVelocity",
    "scrollBurstiness",
    "totalMouseDistance",
    "avgMouseSpeed",
    "fastJitterCount",
    "idleMouseTime",
]


# -----------------------------
# DATA LOADING
# -----------------------------
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def flatten_data(data):
    rows = []
    for entry in data:
        row = entry["features"].copy()
        row["attention_score"] = entry["attention_score"]
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------
# LABEL CREATION (3 CLASS)
# -----------------------------
def create_multiclass_labels(df):
    """
    0 -> Low Attention     (0–40)
    1 -> Neutral Attention (41–70)
    2 -> High Attention    (71–100)
    """
    bins = [0, 40, 80, 100]
    labels = [0, 1, 2]
    return pd.cut(
        df["attention_score"],
        bins=bins,
        labels=labels,
        include_lowest=True
    ).astype(int)


# -----------------------------
# CONFUSION MATRIX PLOT
# -----------------------------
def plot_confusion_matrix(cm):
    labels = ["Low", "Neutral", "High"]

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)

    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()


# -----------------------------
# MAIN
# -----------------------------
def main():
    data = load_json("attention_dataset_1767609985141.json")
    df = flatten_data(data).dropna()

    X = df[FEATURE_COLUMNS].values
    y = create_multiclass_labels(df).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # ---- SCALE ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)


    print("MEAN:", scaler.mean_)
    print("SCALE:", scaler.scale_)

    # ---- MULTICLASS LOGISTIC REGRESSION ----
    model = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=1000
    )
    model.fit(X_train_scaled, y_train)

    # ---- EVALUATION ----
    y_pred = model.predict(X_test_scaled)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Low Attention", "Neutral", "High Attention"]
    ))

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm)

    # ---- SAVE BUNDLE ----
    joblib.dump(
        {
            "model": model,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "features": FEATURE_COLUMNS,
            "class_mapping": {
                0: "Low Attention",
                1: "Neutral Attention",
                2: "High Attention"
            }
        },
        "logistic_attention_multiclass_bundle.pkl"
    )

    # ---- EXPORT MODEL TO JS ----
    js_model = m2c.export_to_javascript(model)

    with open("logistic_attention_multiclass.js", "w") as f:
        f.write(js_model)

    print("\nSaved:")
    print(" - logistic_attention_multiclass_bundle.pkl")
    print(" - logistic_attention_multiclass.js")


if __name__ == "__main__":
    main()