"""Step 2: chronological split + encoding. Scaler, medians and genre/category vocabulary are fitted on TRAIN only
and saved (preprocessor.joblib) so the advisor/app can encode a brand-new game exactly the same way."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pipeline_common import *

TEST_FRACTION = 0.20
CORE_FRACTION = 0.80     # first 80% of TRAIN = fitting part, last 20% of TRAIN = validation (threshold tuning)
MIN_TOKEN_FREQ = 25
MULTI = [("Genres", "genre"), ("Categories", "cat")]


def multihot(series: pd.Series, tokens: list[str], prefix: str) -> pd.DataFrame:
    idx = {t: i for i, t in enumerate(tokens)}
    m = np.zeros((len(series), len(tokens)), dtype=np.int8)
    for r, val in enumerate(series):
        for t in parse_tokens(val):
            if t in idx:
                m[r, idx[t]] = 1
    return pd.DataFrame(m, index=series.index, columns=[f"{prefix}_{t}" for t in tokens])


def main() -> None:
    if not MODEL_CSV.exists():
        raise FileNotFoundError(f"Could not find {MODEL_CSV}. Run clean_dataset.py first.")
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MODEL_CSV, low_memory=False)
    df["_d"] = pd.to_datetime(df["release_date_parsed"])
    df = df.sort_values("_d", kind="mergesort").reset_index(drop=True)
    cutoff = df["_d"].iloc[int(len(df) * (1 - TEST_FRACTION))]
    train_df, test_df = df[df["_d"] < cutoff].copy(), df[df["_d"] >= cutoff].copy()
    y_train, y_test = train_df["high_ownership"].astype(int), test_df["high_ownership"].astype(int)
    print(f"Chronological split at {cutoff.date()}: train={len(train_df):,} (hit {y_train.mean():.2%}) | test={len(test_df):,} (hit {y_test.mean():.2%})")

    base_tr, base_te = train_df[NUM_FEATS].astype(float), test_df[NUM_FEATS].astype(float)
    binary_cols = list(BINARY_FEATS)
    scale_cols = [c for c in NUM_FEATS if c not in binary_cols]
    medians = base_tr[scale_cols].median()
    base_tr[scale_cols] = base_tr[scale_cols].fillna(medians); base_te[scale_cols] = base_te[scale_cols].fillna(medians)
    base_tr[binary_cols] = base_tr[binary_cols].fillna(0); base_te[binary_cols] = base_te[binary_cols].fillna(0)
    scaler = StandardScaler().fit(base_tr[scale_cols])
    base_tr[scale_cols] = scaler.transform(base_tr[scale_cols]); base_te[scale_cols] = scaler.transform(base_te[scale_cols])

    parts_tr, parts_te, vocab = [], [], {}
    for col, prefix in MULTI:
        counts: dict[str, int] = {}
        for val in train_df[col]:
            for t in parse_tokens(val):
                counts[t] = counts.get(t, 0) + 1
        tokens = sorted(t for t, c in counts.items() if c >= MIN_TOKEN_FREQ and not (prefix == "cat" and t in EXCLUDE_CATEGORIES))   # vocabulary from TRAIN only
        vocab[prefix] = tokens
        parts_tr.append(multihot(train_df[col], tokens, prefix)); parts_te.append(multihot(test_df[col], tokens, prefix))
        print(f"Multi-hot '{col}' -> {len(tokens)} features")

    X_train, X_test = pd.concat([base_tr] + parts_tr, axis=1), pd.concat([base_te] + parts_te, axis=1)
    X_train.to_csv(SPLIT_DIR / "X_train.csv", index=False); X_test.to_csv(SPLIT_DIR / "X_test.csv", index=False)
    y_train.to_csv(SPLIT_DIR / "y_train.csv", index=False); y_test.to_csv(SPLIT_DIR / "y_test.csv", index=False)

    joblib.dump(dict(num_feats=NUM_FEATS, binary_cols=binary_cols, scale_cols=scale_cols, medians=medians, scaler=scaler,
                     genre_tokens=vocab["genre"], cat_tokens=vocab["cat"], feature_columns=list(X_train.columns)),
                SPLIT_DIR / "preprocessor.joblib")
    meta = dict(train_rows=len(X_train), test_rows=len(X_test), train_core_rows=int(len(X_train) * CORE_FRACTION),
                cutoff_date=str(cutoff.date()), total_features=X_train.shape[1], train_hit_rate=float(y_train.mean()),
                test_hit_rate=float(y_test.mean()), scaled_numeric_cols=scale_cols, binary_cols=binary_cols)
    (SPLIT_DIR / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved to {SPLIT_DIR.resolve()} | X_train {X_train.shape}, X_test {X_test.shape}")


if __name__ == "__main__":
    main()
