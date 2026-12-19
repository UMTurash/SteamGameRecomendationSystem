from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
MODEL_CSV_PATH = DATASETS_DIR / "games_clean_model.csv"
OUT_DIR = DATASETS_DIR / "processed_split"

TRAIN_QUANTILE = 0.80
MIN_TOKEN_FREQ = 25

EXCLUDE_FROM_X = {
    "high_ownership",
    "owners_min",
    "owners_max",
    "Estimated owners",
    "AppID",
    "Name",
    "Release date",
    "release_date_parsed",
    "Developers",
    "Publishers",
    "Supported languages",
    "Full audio languages",
}

MULTI_LABEL_COLS = ["Genres", "Categories"]


def parse_tokens(cell: object) -> list[str]:
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    text = str(cell).strip().strip("[]").replace("'", "").replace('"', "")
    if not text:
        return []
    seen: list[str] = []
    for part in text.split(","):
        token = part.strip()
        if token and token not in seen:
            seen.append(token)
    return seen


def fit_multihot_vocab(series: pd.Series, prefix: str, min_freq: int) -> tuple[list[str], list[str]]:
    counts: dict[str, int] = {}
    for val in series:
        for tok in parse_tokens(val):
            counts[tok] = counts.get(tok, 0) + 1
    kept = sorted([tok for tok, cnt in counts.items() if cnt >= min_freq])
    return [f"{prefix}_{tok}" for tok in kept], kept


def transform_multihot(series: pd.Series, col_names: list[str], tokens: list[str]) -> pd.DataFrame:
    token_to_idx = {tok: idx for idx, tok in enumerate(tokens)}
    matrix = np.zeros((len(series), len(tokens)), dtype=np.int8)
    for row_idx, val in enumerate(series):
        for tok in parse_tokens(val):
            col_idx = token_to_idx.get(tok)
            if col_idx is not None:
                matrix[row_idx, col_idx] = 1
    return pd.DataFrame(matrix, index=series.index, columns=col_names)


def main() -> None:
    if not MODEL_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_CSV_PATH}. Run clean_dataset.py first."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MODEL_CSV_PATH, low_memory=False)
    print(f"Loaded {MODEL_CSV_PATH}: {df.shape[0]:,} rows x {df.shape[1]} columns")

    if "high_ownership" not in df.columns:
        raise KeyError("Expected 'high_ownership' column in games_clean_model.csv")

    if "release_date_parsed" in df.columns:
        sort_key = pd.to_datetime(df["release_date_parsed"], errors="coerce")
        df = df.assign(_sort_date=sort_key).sort_values(
            ["_sort_date", "release_year"] if "release_year" in df.columns else ["_sort_date"],
            kind="mergesort",
        )
        cutoff_idx = int(len(df) * TRAIN_QUANTILE)
        cutoff_date = df.iloc[cutoff_idx]["_sort_date"]
        train_df = df.iloc[:cutoff_idx].drop(columns=["_sort_date"]).copy()
        test_df = df.iloc[cutoff_idx:].drop(columns=["_sort_date"]).copy()
        print(
            f"Chronological split at {TRAIN_QUANTILE:.0%} quantile "
            f"(cutoff release date ~ {str(cutoff_date)[:10]}): "
            f"train={len(train_df):,}, test={len(test_df):,}"
        )
    elif "release_year" in df.columns:
        df = df.sort_values("release_year", kind="mergesort")
        cutoff_idx = int(len(df) * TRAIN_QUANTILE)
        train_df = df.iloc[:cutoff_idx].copy()
        test_df = df.iloc[cutoff_idx:].copy()
        print(
            f"Chronological split by release_year at {TRAIN_QUANTILE:.0%}: "
            f"train={len(train_df):,}, test={len(test_df):,}"
        )
    else:
        raise KeyError("Need 'release_date_parsed' or 'release_year' for chronological split.")

    y_train = train_df["high_ownership"].astype(int)
    y_test = test_df["high_ownership"].astype(int)
    print(
        f"Train positive rate: {y_train.mean() * 100:.2f}% ({y_train.sum():,}/{len(y_train):,}) | "
        f"Test positive rate: {y_test.mean() * 100:.2f}% ({y_test.sum():,}/{len(y_test):,})"
    )

    mhe_train_parts: list[pd.DataFrame] = []
    mhe_test_parts: list[pd.DataFrame] = []
    vocab_metadata: dict[str, list[str]] = {}

    for col in MULTI_LABEL_COLS:
        if col in train_df.columns:
            prefix = "genre" if col.lower() == "genres" else "cat"
            col_names, tokens = fit_multihot_vocab(train_df[col], prefix=prefix, min_freq=MIN_TOKEN_FREQ)
            vocab_metadata[col] = col_names
            mhe_train_parts.append(transform_multihot(train_df[col], col_names, tokens))
            mhe_test_parts.append(transform_multihot(test_df[col], col_names, tokens))
            print(f"Multi-hot encoded '{col}' -> {len(col_names)} features (min_freq={MIN_TOKEN_FREQ})")

    drop_cols = EXCLUDE_FROM_X | set(MULTI_LABEL_COLS)
    base_feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train_base = train_df[base_feature_cols].copy()
    X_test_base = test_df[base_feature_cols].copy()

    for c in base_feature_cols:
        if pd.api.types.is_bool_dtype(X_train_base[c].dtype):
            X_train_base[c] = X_train_base[c].astype(int)
            X_test_base[c] = X_test_base[c].astype(int)
        elif not pd.api.types.is_numeric_dtype(X_train_base[c].dtype):
            X_train_base[c] = pd.to_numeric(X_train_base[c], errors="coerce")
            X_test_base[c] = pd.to_numeric(X_test_base[c], errors="coerce")


    binary_cols = [
        c
        for c in base_feature_cols
        if set(X_train_base[c].dropna().unique()).issubset({0, 1})
    ]
    scale_cols = [c for c in base_feature_cols if c not in binary_cols]

    if scale_cols:
        train_medians = X_train_base[scale_cols].median()
        X_train_base[scale_cols] = X_train_base[scale_cols].fillna(train_medians)
        X_test_base[scale_cols] = X_test_base[scale_cols].fillna(train_medians)

        scaler = StandardScaler()
        X_train_base[scale_cols] = scaler.fit_transform(X_train_base[scale_cols])
        X_test_base[scale_cols] = scaler.transform(X_test_base[scale_cols])

    if binary_cols:
        X_train_base[binary_cols] = X_train_base[binary_cols].fillna(0).astype(int)
        X_test_base[binary_cols] = X_test_base[binary_cols].fillna(0).astype(int)

    X_train = pd.concat([X_train_base] + mhe_train_parts, axis=1)
    X_test = pd.concat([X_test_base] + mhe_test_parts, axis=1)

    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)

    metadata = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_features": int(X_train.shape[1]),
        "scaled_numeric_cols": scale_cols,
        "binary_cols": binary_cols,
        "multihot_cols": vocab_metadata,
        "train_quantile": TRAIN_QUANTILE,
        "min_token_freq": MIN_TOKEN_FREQ,
    }
    (OUT_DIR / "split_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved processed datasets to: {OUT_DIR.resolve()}")
    print(f"Final feature matrix shape -> X_train: {X_train.shape}, X_test: {X_test.shape}")


if __name__ == "__main__":
    main()
