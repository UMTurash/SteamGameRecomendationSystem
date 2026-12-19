"""Step 4: choose the decision threshold on the VALIDATION slice (last 20% of train), then report TEST once."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from pipeline_common import *

CSV_DIR, ART_DIR = MODEL_OUT / "csv", MODEL_OUT / "artifacts"
MODEL_COL = "Logistic Regression"
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 2)


def sweep(y, p) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(dict(threshold=float(t), precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                         f1=f1_score(y, pred, zero_division=0), pred_positives=int(tp + fp), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn)))
    return pd.DataFrame(rows).round(4)


def main() -> None:
    vp, tp_ = CSV_DIR / "val_predictions.csv", CSV_DIR / "test_predictions.csv"
    if not vp.exists() or not tp_.exists():
        raise FileNotFoundError("Run train_models.py first.")
    val, test = pd.read_csv(vp), pd.read_csv(tp_)
    sv = sweep(val["y_true"].to_numpy(), val[MODEL_COL].to_numpy()); sv.to_csv(CSV_DIR / "threshold_sweep_validation.csv", index=False)
    best_t = float(sv.loc[sv["f1"].idxmax(), "threshold"])               # chosen on validation, NOT on test
    st = sweep(test["y_true"].to_numpy(), test[MODEL_COL].to_numpy()); st.to_csv(CSV_DIR / "threshold_sweep.csv", index=False)
    at = lambda t: st.loc[np.isclose(st["threshold"], t)].iloc[0]
    (ART_DIR / "chosen_threshold.json").write_text(json.dumps(dict(threshold=best_t, source="validation slice (last 20% of train)")), encoding="utf-8")
    lines = [f"Threshold chosen on VALIDATION ({len(val):,} games): {best_t:.2f} (best F1 on validation)",
             "", "TEST results (newest games, reported once):",
             f"  default 0.50   : P={at(0.5)['precision']:.3f} R={at(0.5)['recall']:.3f} F1={at(0.5)['f1']:.3f}",
             f"  chosen {best_t:.2f}   : P={at(best_t)['precision']:.3f} R={at(best_t)['recall']:.3f} F1={at(best_t)['f1']:.3f}",
             "", "Full test sweep:", st.to_string(index=False)]
    (ART_DIR / "threshold_evaluation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
