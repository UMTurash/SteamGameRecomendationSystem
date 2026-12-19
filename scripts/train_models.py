from contextlib import redirect_stdout
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
SPLIT_DIR = DATASETS_DIR / "processed_split"
OUT_BASE = DATASETS_DIR / "model_outputs"
CSV_DIR = OUT_BASE / "csv"
ARTIFACTS_DIR = OUT_BASE / "artifacts"
REPORT_PATH = ARTIFACTS_DIR / "model_comparison_report.txt"

KNN_NEIGHBORS = 21
KNN_N_JOBS = -1
TREE_MAX_DEPTH = 10
TREE_MIN_SAMPLES_LEAF = 50


def load_split_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    required = [
        SPLIT_DIR / "X_train.csv",
        SPLIT_DIR / "X_test.csv",
        SPLIT_DIR / "y_train.csv",
        SPLIT_DIR / "y_test.csv",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing split files: {missing}. Run split_and_encode.py first."
        )

    X_train = pd.read_csv(SPLIT_DIR / "X_train.csv", low_memory=False)
    X_test = pd.read_csv(SPLIT_DIR / "X_test.csv", low_memory=False)
    y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze("columns").astype(int).to_numpy()
    y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze("columns").astype(int).to_numpy()
    return X_train, X_test, y_train, y_test


def build_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=TREE_MAX_DEPTH,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            class_weight="balanced",
            random_state=42,
        ),
        "Naive Bayes (GaussianNB)": GaussianNB(),
        "KNN": KNeighborsClassifier(
            n_neighbors=KNN_NEIGHBORS,
            n_jobs=KNN_N_JOBS,
        ),
    }


def evaluate_model(
    name: str,
    model: object,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, float | str], np.ndarray]:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-scores))
    else:
        y_prob = y_pred.astype(float)
    infer_sec = time.perf_counter() - t1

    metrics = {
        "model": name,
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "train_sec": round(train_sec, 2),
        "infer_sec": round(infer_sec, 2),
    }
    return metrics, y_prob


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_split_data()
    joblib.dump(list(X_train.columns), ARTIFACTS_DIR / "feature_columns.joblib")

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        with redirect_stdout(report_file):
            print(
                f"Loaded split data -> X_train: {X_train.shape}, X_test: {X_test.shape}\n"
                f"Train positive rate: {y_train.mean() * 100:.2f}% ({y_train.sum():,}/{len(y_train):,})\n"
                f"Test positive rate: {y_test.mean() * 100:.2f}% ({y_test.sum():,}/{len(y_test):,})\n"
            )

            models = build_models()
            rows: list[dict[str, float | str]] = []
            prob_cols: dict[str, np.ndarray] = {"y_true": y_test}

            for name, clf in models.items():
                row, y_prob = evaluate_model(name, clf, X_train, y_train, X_test, y_test)
                rows.append(row)
                prob_cols[name] = y_prob
                print(
                    f"[{name}] PR-AUC={row['pr_auc']:.4f} | ROC-AUC={row['roc_auc']:.4f} | "
                    f"F1={row['f1']:.4f} | P={row['precision']:.4f} | R={row['recall']:.4f} | "
                    f"Acc={row['accuracy']:.4f} | fit={row['train_sec']:.2f}s | pred={row['infer_sec']:.2f}s"
                )

            joblib.dump(models["Logistic Regression"], ARTIFACTS_DIR / "logistic_regression.joblib")
            joblib.dump(models, ARTIFACTS_DIR / "trained_models.joblib")

            results_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
            results_df.to_csv(CSV_DIR / "model_comparison.csv", index=False)
            pd.DataFrame(prob_cols).to_csv(CSV_DIR / "test_predictions.csv", index=False)

            print("\n--- Model Comparison Ranked by Test PR-AUC ---")
            print(results_df.to_string(index=False))
            print(f"\nSaved CSVs to:      {CSV_DIR.resolve()}")
            print(f"Saved artifacts to: {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
