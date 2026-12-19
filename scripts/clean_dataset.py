from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent



def resolve_project_dir() -> Path:
    """Find project root containing 'Datasets', defaulting to script parent."""
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
RAW_CSV_PATH = DATASETS_DIR / "games.csv"
RAW_JSON_PATH = DATASETS_DIR / "games.json"

EDA_OUT_CSV = DATASETS_DIR / "games_clean_eda.csv"
MODEL_OUT_CSV = DATASETS_DIR / "games_clean_model.csv"


OWNER_THRESHOLD = 100_000


def parse_owners_range(val: object) -> tuple[float, float]:
    """Extract (min_owners, max_owners) from strings like '100,000 .. 200,000'."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, np.nan
    nums = [int(n.replace(",", "")) for n in re.findall(r"[\d,]+", str(val))]
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), float(nums[0])
    return np.nan, np.nan


def count_list_items(val: object) -> int:
    """Count comma-separated or list-like items in a metadata field."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if isinstance(val, (list, tuple, set)):
        return len([x for x in val if str(x).strip()])
    cleaned = str(val).strip().strip("[]").replace("'", "").replace('"', "")
    if not cleaned:
        return 0
    return len([part.strip() for part in cleaned.split(",") if part.strip()])

def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find {RAW_CSV_PATH}")

    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH, low_memory=False)

    if "AppID" in df.columns:
        df = df.drop_duplicates(subset=["AppID"]).reset_index(drop=True)
    else:
        df = df.drop_duplicates().reset_index(drop=True)

    if "Estimated owners" in df.columns:
        bounds = df["Estimated owners"].apply(parse_owners_range)
        df["owners_min"] = [b[0] for b in bounds]
        df["owners_max"] = [b[1] for b in bounds]
        df = df.dropna(subset=["owners_min"]).copy()
        df["high_ownership"] = (df["owners_min"] >= OWNER_THRESHOLD).astype(int)

    if "Price" in df.columns:
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0.0)
        df["is_free"] = (df["Price"] <= 0.0).astype(int)
        df["log_price"] = np.log1p(df["Price"].clip(lower=0.0))

    if "Release date" in df.columns:
        parsed_dates = pd.to_datetime(df["Release date"], format="mixed", errors="coerce")
        df["release_date_parsed"] = parsed_dates.dt.strftime("%Y-%m-%d")
        df["release_year"] = parsed_dates.dt.year
        df["release_month"] = parsed_dates.dt.month

    for col, out_col in [
        ("Supported languages", "language_count"),
        ("Full audio languages", "full_audio_lang_count"),
    ]:
        if col in df.columns and out_col not in df.columns:
            df[out_col] = df[col].apply(count_list_items)

    plat_cols = [c for c in ["Windows", "Mac", "Linux"] if c in df.columns]
    if plat_cols:
        for p in plat_cols:
            df[p] = df[p].astype(str).str.lower().isin({"true", "1", "yes"}).astype(int)
        df["platform_count"] = df[plat_cols].sum(axis=1)

    df.to_csv(EDA_OUT_CSV, index=False)

    post_release_cols = {
        "Peak CCU",
        "Median playtime forever",
        "Median playtime two weeks",
        "Average playtime forever",
        "Average playtime two weeks",
        "Positive",
        "Negative",
        "User score",
        "Score rank",
        "Metacritic score",
        "Recommendations",
    }
    keep_model_cols = [c for c in df.columns if c not in post_release_cols]
    df[keep_model_cols].to_csv(MODEL_OUT_CSV, index=False)

    print(f"Saved EDA dataset:   {EDA_OUT_CSV} ({df.shape[0]:,} rows x {df.shape[1]} cols)")
    print(f"Saved Model dataset: {MODEL_OUT_CSV} ({df.shape[0]:,} rows x {len(keep_model_cols)} cols)")


if __name__ == "__main__":
    main()
