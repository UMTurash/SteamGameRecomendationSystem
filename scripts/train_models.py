"""Step 3: baseline + 5 models, time-aware CV, feature importance, ablation. Saves artifacts for the advisor/app."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from pipeline_common import *

CSV_DIR, ART_DIR = MODEL_OUT / "csv", MODEL_OUT / "artifacts"
REPORT_PATH = ART_DIR / "model_comparison_report.txt"
KNN_TRAIN_CAP = 30_000
report: list[str] = []


def say(s: str = "") -> None:
    print(s); report.append(s)


def build_models() -> dict[str, object]:
    return {
        "Baseline (majority)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=10, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=RANDOM_STATE),
        "Naive Bayes (GaussianNB)": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=21, weights="distance", n_jobs=-1),
    }


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True); ART_DIR.mkdir(parents=True, exist_ok=True)
    need = [SPLIT_DIR / f for f in ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv", "split_metadata.json"]]
    if any(not p.exists() for p in need):
        raise FileNotFoundError("Missing split files. Run split_and_encode.py first.")
    X_train, X_test = pd.read_csv(SPLIT_DIR / "X_train.csv"), pd.read_csv(SPLIT_DIR / "X_test.csv")
    y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze("columns").astype(int).to_numpy()
    y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze("columns").astype(int).to_numpy()
    n_core = json.loads((SPLIT_DIR / "split_metadata.json").read_text())["train_core_rows"]
    joblib.dump(list(X_train.columns), ART_DIR / "feature_columns.joblib")
    say(f"X_train {X_train.shape} (hit {y_train.mean():.2%}) | X_test {X_test.shape} (hit {y_test.mean():.2%})")

    # validation predictions: Logistic Regression trained on the first 80% of TRAIN, scored on the last 20% of TRAIN.
    # evaluate_thresholds.py tunes the decision threshold here, so the TEST set is never used for tuning.
    lr_core = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE).fit(X_train.iloc[:n_core], y_train[:n_core])
    pd.DataFrame({"y_true": y_train[n_core:], "Logistic Regression": lr_core.predict_proba(X_train.iloc[n_core:])[:, 1]}).to_csv(CSV_DIR / "val_predictions.csv", index=False)

    models, rows, probs = build_models(), [], {"y_true": y_test}
    for name, m in models.items():
        t0 = time.perf_counter()
        if name == "KNN" and len(X_train) > KNN_TRAIN_CAP:          # KNN is O(n) per query: train on a random subsample
            idx = X_train.sample(KNN_TRAIN_CAP, random_state=RANDOM_STATE).index
            m.fit(X_train.loc[idx], y_train[idx])
        else:
            m.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        p, pred = m.predict_proba(X_test)[:, 1], m.predict(X_test)
        probs[name] = p
        rows.append(dict(model=name, pr_auc=average_precision_score(y_test, p), roc_auc=roc_auc_score(y_test, p),
                         f1=f1_score(y_test, pred, zero_division=0), precision=precision_score(y_test, pred, zero_division=0),
                         recall=recall_score(y_test, pred), accuracy=accuracy_score(y_test, pred), fit_sec=fit_s))
        r = rows[-1]; say(f"[{name}] PR-AUC={r['pr_auc']:.4f} ROC-AUC={r['roc_auc']:.4f} F1={r['f1']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} Acc={r['accuracy']:.4f}")
    res = pd.DataFrame(rows).round(4)
    res.sort_values("pr_auc", ascending=False).to_csv(CSV_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(probs).to_csv(CSV_DIR / "test_predictions.csv", index=False)
    say("\nNote: the baseline predicts 'not a hit' for everything, so its accuracy looks fine but F1/recall are 0.")

    joblib.dump(models["Logistic Regression"], ART_DIR / "logistic_regression.joblib")
    joblib.dump(models["Random Forest"], ART_DIR / "random_forest.joblib", compress=3)
    joblib.dump({k: v for k, v in models.items() if k != "Random Forest"}, ART_DIR / "trained_models.joblib")

    # time-aware cross-validation on TRAIN (each fold validates on later games than it trains on)
    say("\nTime-series cross-validation (5 folds, on train):")
    cv_models = {"Logistic Regression": build_models()["Logistic Regression"], "Decision Tree": build_models()["Decision Tree"],
                 "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)}
    cv_rows = []
    for n, m in cv_models.items():
        s = cross_validate(m, X_train, y_train, cv=TimeSeriesSplit(5), scoring=["f1", "average_precision"])
        cv_rows.append(dict(model=n, f1_mean=s["test_f1"].mean(), f1_std=s["test_f1"].std(), pr_auc_mean=s["test_average_precision"].mean(), pr_auc_std=s["test_average_precision"].std()))
        say(f"  {n}: F1={cv_rows[-1]['f1_mean']:.3f}+-{cv_rows[-1]['f1_std']:.3f}  PR-AUC={cv_rows[-1]['pr_auc_mean']:.3f}+-{cv_rows[-1]['pr_auc_std']:.3f}")
    pd.DataFrame(cv_rows).round(4).to_csv(CSV_DIR / "model_cv.csv", index=False)

    # interpretation
    cols = list(X_train.columns)
    pd.Series(models["Random Forest"].feature_importances_, index=cols).sort_values(ascending=False).rename("importance").to_csv(CSV_DIR / "rf_feature_importance.csv")
    coef = pd.Series(models["Logistic Regression"].coef_[0], index=cols).sort_values().rename("coefficient")
    coef.to_csv(CSV_DIR / "logreg_coefficients.csv")
    say("\nTop RF features: " + ", ".join(pd.read_csv(CSV_DIR / "rf_feature_importance.csv", index_col=0)["importance"].head(6).index))
    say("LR raises hit odds: " + ", ".join(coef.tail(5).index) + " | lowers: " + ", ".join(coef.head(5).index))

    # ablation: how much does developer/publisher history matter?
    hist = [c for c in cols if c in HISTORY_FEATS]
    ab = RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE).fit(X_train.drop(columns=hist), y_train)
    pab = ab.predict_proba(X_test.drop(columns=hist))[:, 1]
    rf_pr = float(res.loc[res["model"] == "Random Forest", "pr_auc"].iloc[0])
    pd.DataFrame([dict(setting="with developer/publisher history", pr_auc=rf_pr),
                  dict(setting="without history", pr_auc=average_precision_score(y_test, pab))]).round(4).to_csv(CSV_DIR / "ablation_history.csv", index=False)
    say(f"\nAblation (RF PR-AUC): with history {rf_pr:.3f} | without {average_precision_score(y_test, pab):.3f}")
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    say(f"Saved CSVs to {CSV_DIR.resolve()} and artifacts to {ART_DIR.resolve()}")


if __name__ == "__main__":
    main()
