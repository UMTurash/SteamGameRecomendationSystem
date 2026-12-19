"""Step 5: PR curves for all models, validation-based threshold plot, confusion matrices."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from pipeline_common import *

CSV_DIR, ART_DIR = MODEL_OUT / "csv", MODEL_OUT / "artifacts"
MODEL_COL = "Logistic Regression"


def main() -> None:
    need = [CSV_DIR / "test_predictions.csv", CSV_DIR / "threshold_sweep_validation.csv", ART_DIR / "chosen_threshold.json"]
    if any(not p.exists() for p in need):
        raise FileNotFoundError("Run train_models.py and evaluate_thresholds.py first.")
    test, sv = pd.read_csv(need[0]), pd.read_csv(need[1])
    t_star = json.loads(need[2].read_text())["threshold"]
    y = test["y_true"].to_numpy(); base = y.mean()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)
    for c in [c for c in test.columns if c != "y_true"]:
        pr, rc, _ = precision_recall_curve(y, test[c]); ax[0].plot(rc, pr, label=f"{c} (AP={average_precision_score(y, test[c]):.3f})")
    ax[0].axhline(base, ls="--", c="gray", label=f"no-skill ({base:.1%})")
    ax[0].set(xlabel="recall", ylabel="precision", title="Precision-Recall curves on the TEST set (newest games)"); ax[0].legend(fontsize=7)
    for col, mk in [("precision", "o"), ("recall", "^"), ("f1", "s")]:
        ax[1].plot(sv["threshold"], sv[col], marker=mk, label=col)
    ax[1].axvline(t_star, c="green", ls="--", label=f"chosen t={t_star:.2f} (validation)")
    ax[1].set(xlabel="threshold", title="Threshold sweep on the VALIDATION slice"); ax[1].legend()
    plt.tight_layout(); plt.savefig(ART_DIR / "model_pr_curves.png"); plt.close()

    names = ["Baseline (majority)", MODEL_COL, "Random Forest"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), dpi=150)
    for a, n in zip(ax, names):
        t = 0.5 if n.startswith("Base") else t_star if n == MODEL_COL else 0.5
        cm = confusion_matrix(y, (test[n] >= t).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=a, cbar=False, xticklabels=["not hit", "hit"], yticklabels=["not hit", "hit"])
        a.set(title=f"{n} (t={t:.2f})", xlabel="predicted", ylabel="actual")
    plt.tight_layout(); plt.savefig(ART_DIR / "confusion_matrices.png"); plt.close()

    imp = pd.read_csv(CSV_DIR / "rf_feature_importance.csv", index_col=0)["importance"].head(15)[::-1]
    coef = pd.read_csv(CSV_DIR / "logreg_coefficients.csv", index_col=0)["coefficient"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    imp.plot.barh(ax=ax[0], color="darkorange", title="Random Forest: top 15 features")
    pd.concat([coef.head(8), coef.tail(8)]).plot.barh(ax=ax[1], color=["crimson"] * 8 + ["seagreen"] * 8, title="Logistic Regression coefficients (red lowers, green raises hit odds)")
    plt.tight_layout(); plt.savefig(ART_DIR / "feature_importance.png"); plt.close()
    print(f"Saved plots to {ART_DIR.resolve()}")


if __name__ == "__main__":
    main()
