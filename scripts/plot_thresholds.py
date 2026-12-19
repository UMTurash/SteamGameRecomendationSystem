from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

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
SWEEP_PATH = CSV_DIR / "threshold_sweep.csv"
PLOT_PATH = ARTIFACTS_DIR / "logreg_threshold_analysis.png"

MODEL_COL = "Logistic Regression"


def main() -> None:
    if not PREDS_PATH.exists() or not SWEEP_PATH.exists():
        raise FileNotFoundError(
            f"Expected both {PREDS_PATH} and {SWEEP_PATH}. "
            "Run train_models.py and evaluate_thresholds.py first."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_df = pd.read_csv(PREDS_PATH)
    sweep_df = pd.read_csv(SWEEP_PATH)

    y_true = preds_df["y_true"].astype(int).to_numpy()
    y_prob = preds_df[MODEL_COL].astype(float).to_numpy()

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    base_rate = float(y_true.mean())

    fig, (ax_pr, ax_th) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Precision-Recall Curve with operating point markers
    ax_pr.plot(
        recall_curve,
        precision_curve,
        color="#1f77b4",
        linewidth=2.2,
        label=f"PR Curve (PR-AUC = {pr_auc:.4f})",
    )
    ax_pr.axhline(
        base_rate,
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.2,
        label=f"Test Base Rate ({base_rate * 100:.2f}%)",
    )

    highlight_specs = [
        (0.50, "#d95f02", "o", (18, 22), "t=0.50 (Default)"),
        (0.85, "#2ca02c", "s", (16, 78), "t=0.85 (Sweep)"),
    ]
    for target_t, color, marker, offset, label_prefix in highlight_specs:
        row = sweep_df.iloc[(sweep_df["threshold"] - target_t).abs().argsort()[:1]].iloc[0]
        ax_pr.scatter(
            row["recall"],
            row["precision"],
            color=color,
            marker=marker,
            s=65,
            zorder=5,
        )
        ax_pr.annotate(
            f"{label_prefix}\nP={row['precision']:.3f}, R={row['recall']:.3f}, F1={row['f1']:.3f}",
            xy=(row["recall"], row["precision"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
        )

    ax_pr.set_title("Logistic Regression — Precision-Recall Curve", fontsize=11.5, fontweight="bold")
    ax_pr.set_xlabel("Recall (True Positive Rate)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(-0.01, max(0.58, float(precision_curve.max()) * 1.15))
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    ax_pr.legend(loc="upper right", frameon=True)

    # Panel 2: Threshold sweep across cutoffs
    ax_th.plot(
        sweep_df["threshold"],
        sweep_df["precision"],
        marker="o",
        markersize=4,
        color="#1f77b4",
        linewidth=1.8,
        label="Precision",
    )
    ax_th.plot(
        sweep_df["threshold"],
        sweep_df["recall"],
        marker="^",
        markersize=4,
        color="#d95f02",
        linewidth=1.8,
        label="Recall",
    )
    ax_th.plot(
        sweep_df["threshold"],
        sweep_df["f1"],
        marker="s",
        markersize=4.5,
        color="#2ca02c",
        linewidth=2.2,
        label="F1 Score",
    )
    ax_th.axvline(0.50, color="#d95f02", linestyle="--", linewidth=1.1, alpha=0.7)
    ax_th.axvline(0.85, color="#2ca02c", linestyle="--", linewidth=1.1, alpha=0.7)

    ax_th.set_title("Operating-Point Metrics Across Thresholds", fontsize=11.5, fontweight="bold")
    ax_th.set_xlabel("Probability Threshold")
    ax_th.set_ylabel("Score (Precision / Recall / F1)")
    ax_th.set_xlim(0.03, 0.97)
    ax_th.set_ylim(-0.02, 1.05)
    ax_th.grid(True, linestyle=":", alpha=0.5)

    ax_cnt = ax_th.twinx()
    ax_cnt.plot(
        sweep_df["threshold"],
        sweep_df["pred_positives"],
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.5,
        label="Predicted Positives",
    )
    ax_cnt.set_ylabel("Predicted Positives Count", color="#555555")
    ax_cnt.tick_params(axis="y", colors="#555555")

    lines_1, labels_1 = ax_th.get_legend_handles_labels()
    lines_2, labels_2 = ax_cnt.get_legend_handles_labels()
    ax_th.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", frameon=True)

    fig.suptitle(
        f"Steam High-Ownership (>=100k) — Chronological Test Set (n={len(y_true):,}; {base_rate * 100:.2f}% Positives)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved threshold plot to: {PLOT_PATH.resolve()}")


if __name__ == "__main__":
    main()
