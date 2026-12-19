from contextlib import redirect_stdout
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline_common import DATASETS_DIR, EDA_CSV as EDA_CSV_PATH
OUT_DIR = DATASETS_DIR / "eda_outputs"
PLOTS_DIR = OUT_DIR / "plots"
REPORT_PATH = OUT_DIR / "eda_report.txt"


def split_tokens(series: pd.Series) -> pd.Series:
    """Explode comma-separated or list-formatted tokens into a flat series."""
    tokens: list[str] = []
    for val in series.dropna():
        cleaned = str(val).strip().strip("[]").replace("'", "").replace('"', "")
        for part in cleaned.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    return pd.Series(tokens, dtype="string")


def main() -> None:
    if not EDA_CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find {EDA_CSV_PATH}. Run clean_dataset.py first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(EDA_CSV_PATH, low_memory=False)

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        with redirect_stdout(report_file):
            print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

            missing_df = pd.DataFrame(
                {
                    "missing_count": df.isna().sum(),
                    "missing_pct": (df.isna().mean() * 100).round(2),
                    "dtype": df.dtypes.astype(str),
                }
            ).sort_values("missing_count", ascending=False)
            missing_df.to_csv(OUT_DIR / "cleaned_missingness.csv")

            if "high_ownership" in df.columns:
                target_dist = (
                    df["high_ownership"]
                    .value_counts(dropna=False)
                    .rename_axis("high_ownership")
                    .reset_index(name="count")
                )
                target_dist["share_pct"] = (target_dist["count"] / len(df) * 100).round(2)
                target_dist.to_csv(OUT_DIR / "target_distribution.csv", index=False)
                print("--- Target Distribution (high_ownership) ---")
                print(target_dist.to_string(index=False))

            if "Estimated owners" in df.columns:
                owners_dist = (
                    df["Estimated owners"]
                    .value_counts(dropna=False)
                    .rename_axis("Estimated owners")
                    .reset_index(name="count")
                )
                owners_dist["share_pct"] = (owners_dist["count"] / len(df) * 100).round(2)
                owners_dist.to_csv(OUT_DIR / "estimated_owners_distribution.csv", index=False)

            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                num_summary = df[num_cols].describe().T
                num_summary.to_csv(OUT_DIR / "numeric_summary.csv")

            if "release_year" in df.columns:
                agg_map: dict[str, tuple[str, str]] = {
                    "count": ("AppID" if "AppID" in df.columns else num_cols[0], "count")
                }
                if "high_ownership" in df.columns:
                    agg_map["hit_rate"] = ("high_ownership", "mean")
                by_year = (
                    df.dropna(subset=["release_year"])
                    .assign(release_year=lambda d: d["release_year"].astype(int))
                    .groupby("release_year", as_index=False)
                    .agg(**agg_map)
                )
                if "hit_rate" in by_year.columns:
                    by_year["hit_rate_pct"] = (by_year["hit_rate"] * 100).round(2)
                by_year.to_csv(OUT_DIR / "by_release_year.csv", index=False)

                fig, ax1 = plt.subplots(figsize=(10, 4.5), dpi=160)
                ax1.bar(by_year["release_year"], by_year["count"], color="#4c78a8", alpha=0.8, label="Games Released")
                ax1.set_xlabel("Release Year")
                ax1.set_ylabel("Game Count", color="#4c78a8")
                if "hit_rate_pct" in by_year.columns:
                    ax2 = ax1.twinx()
                    ax2.plot(by_year["release_year"], by_year["hit_rate_pct"], color="#e45756", marker="o", markersize=3, label="Hit Rate (%)")
                    ax2.set_ylabel("High Ownership Rate (%)", color="#e45756")
                ax1.set_title("Steam Releases & High-Ownership Hit Rate by Year")
                fig.tight_layout()
                fig.savefig(PLOTS_DIR / "releases_and_hit_rate_by_year.png", dpi=160)
                plt.close(fig)

            if "is_free" in df.columns and "high_ownership" in df.columns:
                by_free = df.groupby("is_free", as_index=False).agg(
                    count=("is_free", "size"),
                    hit_rate=("high_ownership", "mean"),
                )
                by_free["hit_rate_pct"] = (by_free["hit_rate"] * 100).round(2)
                by_free.to_csv(OUT_DIR / "by_is_free.csv", index=False)

            plat_cols = [c for c in ["Windows", "Mac", "Linux"] if c in df.columns]
            if plat_cols:
                plat_rows = []
                for p in plat_cols:
                    sub = df[df[p] == 1]
                    row = {"platform": p, "count": len(sub)}
                    if "high_ownership" in df.columns:
                        row["hit_rate_pct"] = round(float(sub["high_ownership"].mean() * 100), 2)
                    plat_rows.append(row)
                pd.DataFrame(plat_rows).to_csv(OUT_DIR / "by_platform.csv", index=False)

            for col, out_name in [("Genres", "top_genres.csv"), ("Categories", "top_categories.csv")]:
                if col in df.columns:
                    toks = split_tokens(df[col])
                    top_df = (
                        toks.value_counts()
                        .head(25)
                        .rename_axis(col.lower())
                        .reset_index(name="count")
                    )
                    top_df["share_pct"] = (top_df["count"] / len(df) * 100).round(2)
                    top_df.to_csv(OUT_DIR / out_name, index=False)

            if "high_ownership" in df.columns and len(num_cols) > 1:
                corr_series = (
                    df[num_cols]
                    .corr(method="spearman")["high_ownership"]
                    .drop(labels=["high_ownership"], errors="ignore")
                    .dropna()
                    .sort_values(key=np.abs, ascending=False)
                )
                corr_df = corr_series.rename("spearman_r").reset_index().rename(columns={"index": "feature"})
                corr_df.to_csv(OUT_DIR / "spearman_with_target.csv", index=False)

            if "Price" in df.columns:
                fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
                ax_raw.hist(df["Price"].clip(upper=100), bins=40, color="#4c78a8")
                ax_raw.set_title("Price (Capped at $100)")
                ax_raw.set_xlabel("Price ($)")
                log_vals = np.log1p(df["Price"].clip(lower=0))
                ax_log.hist(log_vals, bins=40, color="#72b7b2")
                ax_log.set_title("log1p(Price)")
                ax_log.set_xlabel("log1p(Price)")
                fig.tight_layout()
                fig.savefig(PLOTS_DIR / "price_distribution.png", dpi=160)
                plt.close(fig)

            # Post-release columns appear ONLY here: they track owners closely, which is exactly why they are leakage.
            import seaborn as sns
            post = [c for c in ["Peak CCU", "Positive", "Negative", "Recommendations", "Average playtime forever", "Median playtime forever", "Metacritic score", "owners_min", "Price"] if c in df.columns]
            if len(post) > 2:
                corr = df[post].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
                corr.to_csv(OUT_DIR / "post_release_correlation.csv")
                plt.figure(figsize=(9, 7), dpi=150); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
                plt.title("Spearman correlation: post-release columns vs owners (EDA only, never model features)")
                plt.tight_layout(); plt.savefig(PLOTS_DIR / "leakage_correlation.png"); plt.close()
            reg = [c for c in df.columns if str(c).lower().startswith(("price_", "ratio_"))]
            if reg:   # regional prices cover only a sample of games: analysed as a subset, not forced on every row
                sub = df[df[reg].notna().any(axis=1)]
                print(f"Regional price columns: {reg} | rows with values: {len(sub):,} ({len(sub) / len(df):.1%})")
                sub.groupby("high_ownership")[reg].mean().T.to_csv(OUT_DIR / "regional_prices_by_hit.csv")
            print(f"\nSaved EDA outputs to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
