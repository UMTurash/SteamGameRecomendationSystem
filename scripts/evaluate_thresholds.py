from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
OUT_BASE = DATASETS_DIR / "model_outputs"
CSV_DIR = OUT_BASE / "csv"
ARTIFACTS_DIR = OUT_BASE / "artifacts"
PREDS_PATH = CSV_DIR / "test_predictions.csv"
REPORT_PATH = ARTIFACTS_DIR / "threshold_evaluation_report.txt"

MODEL_COL = "Logistic Regression"
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 2)


def evaluate_threshold_grid(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(thresh),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "pred_positives": int(tp + fp),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    if not PREDS_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {PREDS_PATH}. Run train_models.py first."
        )

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_df = pd.read_csv(PREDS_PATH)
    if "y_true" not in preds_df.columns or MODEL_COL not in preds_df.columns:
        raise KeyError(
            f"Expected 'y_true' and '{MODEL_COL}' columns in {PREDS_PATH}. "
            f"Available columns: {list(preds_df.columns)}"
        )

    y_true = preds_df["y_true"].astype(int).to_numpy()
    y_prob = preds_df[MODEL_COL].astype(float).to_numpy()

    sweep_df = evaluate_threshold_grid(y_true, y_prob, THRESHOLDS)
    sweep_path = CSV_DIR / "threshold_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)

    best_idx = int(sweep_df["f1"].idxmax())
    best_row = sweep_df.iloc[best_idx]
    default_row = sweep_df.loc[np.isclose(sweep_df["threshold"], 0.50)].iloc[0]

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        with redirect_stdout(report_file):
            print(
                f"Evaluating '{MODEL_COL}' on {len(y_true):,} test rows "
                f"({y_true.sum():,} positives = {y_true.mean() * 100:.2f}%)\n"
            )
            print("--- Default Threshold (0.50) ---")
            print(default_row.to_string())

            print("\n--- Highest F1 Threshold on Grid ---")
            print(best_row.to_string())

            print("\n--- Full Threshold Sweep (0.05 to 0.95) ---")
            print(sweep_df.to_string(index=False))

            print(f"\nSaved threshold sweep to: {sweep_path.resolve()}")
            print(f"Saved report to: {REPORT_PATH.resolve()}")


if __name__ == "__main__":
    main()
