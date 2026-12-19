"""Step 1: clean the raw Steam CSV, build the target and the pre-release features.

Writes two files:
  games_clean_eda.csv    everything incl. post-release columns (EDA / describing clusters / rules ONLY)
  games_clean_model.csv  whitelist of identifiers + pre-release features (the only thing models may see)
"""
import os
import numpy as np
import pandas as pd
import re
from pipeline_common import *

RAW_CSV_PATH = DATASETS_DIR / "games.csv"
# Owner counts accumulate over time, so games released shortly before the data snapshot have not had time to reach 100k
# (right-censored labels). We drop the most recent MATURITY_MONTHS of releases. Override: set env var MATURITY_MONTHS (0 = keep all).
MATURITY_MONTHS = int(os.environ.get("MATURITY_MONTHS", "12"))

CANON = ['AppID', 'Name', 'Release date', 'Estimated owners', 'Peak CCU', 'Required age', 'Price', 'Discount', 'DLC count',
         'About the game', 'Supported languages', 'Full audio languages', 'Reviews', 'Header image', 'Website', 'Support url',
         'Support email', 'Windows', 'Mac', 'Linux', 'Metacritic score', 'Metacritic url', 'User score', 'Positive', 'Negative',
         'Score rank', 'Achievements', 'Recommendations', 'Notes', 'Average playtime forever', 'Average playtime two weeks',
         'Median playtime forever', 'Median playtime two weeks', 'Developers', 'Publishers', 'Categories', 'Genres', 'Tags',
         'Screenshots', 'Movies']
HEAVY_TEXT = ['About the game', 'Reviews', 'Header image', 'Screenshots', 'Movies', 'Metacritic url', 'Support url',
              'Website', 'Support email', 'Notes']   # dropped from the EDA csv after features are derived (keeps it small)


def parse_owners_range(val: object) -> tuple[float, float]:
    """'100000 - 200000' or '100,000 .. 200,000' -> (100000, 200000)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, np.nan
    nums = [int(n.replace(",", "")) for n in re.findall(r"[\d,]*\d", str(val))]
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), float(nums[0])
    return np.nan, np.nan


def count_list_items(val: object) -> int:
    return len(parse_tokens(val))


def count_items(val: object) -> int:
    """Number of comma-separated entries (no de-duplication, e.g. many screenshot URLs)."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or not str(val).strip():
        return 0
    return len([p for p in str(val).split(",") if p.strip()])


def load_raw() -> pd.DataFrame:
    header = pd.read_csv(RAW_CSV_PATH, nrows=0).columns.tolist()
    if "DiscountDLC count" in header:        # known glitch in one version of the dataset (two header names fused)
        print("Applied header-shift fix")
        return pd.read_csv(RAW_CSV_PATH, skiprows=1, names=CANON, index_col=False, low_memory=False)
    return pd.read_csv(RAW_CSV_PATH, index_col=False, low_memory=False)


def history_features(df: pd.DataFrame, name_col: str, prefix: str) -> None:
    """Track record of the first-listed developer/publisher using ONLY games released strictly before this one."""
    key = df[name_col].fillna("").astype(str).str.split(",").str[0].str.strip()
    known = (key != "").to_numpy()
    tmp = pd.DataFrame({"key": key.where(key != "", "__unknown__").to_numpy(), "date": df["_date"].to_numpy(),
                        "hit": df["high_ownership"].to_numpy()})
    g = tmp.groupby(["key", "date"]).agg(n=("hit", "size"), h=("hit", "sum")).reset_index().sort_values("date")
    g["prev_n"] = g.groupby("key")["n"].cumsum() - g["n"]
    g["prev_h"] = g.groupby("key")["h"].cumsum() - g["h"]
    m = tmp.merge(g[["key", "date", "prev_n", "prev_h"]], on=["key", "date"], how="left")
    prev_n = m["prev_n"].to_numpy(dtype=float); prev_h = m["prev_h"].to_numpy(dtype=float)
    prev_n[~known] = 0; prev_h[~known] = 0
    df[f"{prefix}_prev_games"] = prev_n
    df[f"{prefix}_hit_rate"] = np.where(prev_n > 0, prev_h / np.maximum(prev_n, 1), 0.0)
    df[f"{prefix}_is_new"] = (prev_n == 0).astype(int)


def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find {RAW_CSV_PATH}")
    df = load_raw()
    log = [("raw rows", len(df))]

    df = df.drop_duplicates(subset=["AppID"]) if "AppID" in df.columns else df.drop_duplicates()
    log.append(("after removing duplicates", len(df)))

    for c in CANON:                                   # tolerate versions of the file that lack some columns
        if c not in df.columns:
            df[c] = np.nan

    b = df["Estimated owners"].apply(parse_owners_range)
    df["owners_min"] = [x[0] for x in b]; df["owners_max"] = [x[1] for x in b]
    df = df.dropna(subset=["owners_min"])
    df = df[df["owners_max"] > 0]                     # '0 - 0' = no owner data: missing, not "flop"
    log.append(("after dropping rows with no owner data (0 - 0)", len(df)))
    df["high_ownership"] = (df["owners_min"] >= OWNER_THRESHOLD).astype(int)

    parsed = pd.to_datetime(df["Release date"], format="mixed", errors="coerce")
    df = df.assign(_date=parsed)
    df = df[df["_date"].notna() & (df["_date"] <= pd.Timestamp.today())]   # drops 'Coming soon' / unreleased
    log.append(("after removing unreleased / unparseable dates", len(df)))

    if MATURITY_MONTHS > 0:
        snap = df["_date"].max(); cut = snap - pd.DateOffset(months=MATURITY_MONTHS)
        df = df[df["_date"] <= cut]
        log.append((f"after dropping games released after {cut.date()} (last {MATURITY_MONTHS} months of data)", len(df)))

    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df[df["Price"].notna() & (df["Price"] >= 0)].copy()
    log.append(("after dropping invalid prices", len(df)))
    df["is_free"] = (df["Price"] <= 0.0).astype(int)
    df["log_price"] = np.log1p(df["Price"])

    df["release_date_parsed"] = df["_date"].dt.strftime("%Y-%m-%d")
    df["release_year"] = df["_date"].dt.year
    df["release_month"] = df["_date"].dt.month
    df["release_quarter"] = df["_date"].dt.quarter

    df["required_age"] = pd.to_numeric(df["Required age"], errors="coerce").fillna(0)
    df["language_count"] = df["Supported languages"].apply(count_list_items)
    df["full_audio_lang_count"] = df["Full audio languages"].apply(count_list_items)
    df["screenshot_count"] = df["Screenshots"].apply(count_items)
    df["movie_count"] = df["Movies"].apply(count_items)
    df["genre_count"] = df["Genres"].apply(count_list_items)
    df["category_count"] = df["Categories"].apply(count_list_items)
    df["desc_words"] = df["About the game"].fillna("").astype(str).str.split().str.len()
    df["has_website"] = df["Website"].notna().astype(int)
    df["has_support_url"] = df["Support url"].notna().astype(int)
    df["has_support_email"] = df["Support email"].notna().astype(int)

    for p in ["Windows", "Mac", "Linux"]:
        df[p] = df[p].astype(str).str.lower().isin({"true", "1", "yes"}).astype(int)
    df["platform_count"] = df[["Windows", "Mac", "Linux"]].sum(axis=1)

    df = df.sort_values("_date", kind="mergesort").reset_index(drop=True)
    history_features(df, "Developers", "dev")
    history_features(df, "Publishers", "pub")
    first = lambda s: s.fillna("").astype(str).str.split(",").str[0].str.strip()
    df["self_published"] = ((first(df["Developers"]) == first(df["Publishers"])) & (first(df["Developers"]) != "")).astype(int)

    for c in ["Metacritic score", "User score", "Average playtime forever", "Median playtime forever"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(0, np.nan)   # zero-coded = missing (EDA only)

    eda = df.drop(columns=["_date"] + HEAVY_TEXT, errors="ignore")
    eda.to_csv(EDA_CSV, index=False)

    keep = ["AppID", "Name", "Estimated owners", "owners_min", "owners_max", "high_ownership", "Release date",
            "release_date_parsed", "Genres", "Categories"] + NUM_FEATS
    df[keep].to_csv(MODEL_CSV, index=False)

    print("Cleaning log:")
    for k, v in log:
        print(f"  {k:55s} {v:>10,}")
    print(f"Hit rate (>= {OWNER_THRESHOLD:,} owners): {df['high_ownership'].mean():.2%}")
    print(f"Saved EDA dataset:   {EDA_CSV} ({eda.shape[0]:,} rows x {eda.shape[1]} cols)")
    print(f"Saved Model dataset: {MODEL_CSV} ({df.shape[0]:,} rows x {len(keep)} cols, whitelist of pre-release features)")


if __name__ == "__main__":
    main()
