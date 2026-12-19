from contextlib import redirect_stdout
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    """Find project root containing 'Datasets', defaulting to script parent."""
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
MODEL_CSV_PATH = DATASETS_DIR / "games_clean_model.csv"
EDA_CSV_PATH = DATASETS_DIR / "games_clean_eda.csv"

OUT_BASE = DATASETS_DIR / "cluster_outputs"
CSV_DIR = OUT_BASE / "csv"
ARTIFACTS_DIR = OUT_BASE / "artifacts"
REPORT_PATH = ARTIFACTS_DIR / "clustering_report.txt"
K_PLOT_PATH = ARTIFACTS_DIR / "k_selection_diagnostics.png"
PROFILE_PLOT_PATH = ARTIFACTS_DIR / "cluster_profiles_k5.png"

K_CANDIDATES = [4, 5, 6, 8]
DEFAULT_K = 5
MIN_TOKEN_FREQ = 50
TOP_TAGS_PER_CLUSTER = 8
SILHOUETTE_SAMPLE_SIZE = 20_000
RANDOM_STATE = 42

EXCLUDE_COLS = {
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
    "Price",
}

MULTI_LABEL_COLS = ["Genres", "Categories"]


def parse_tokens(cell: object) -> list[str]:
    """Parse comma-separated or list-like strings into unique tokens."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    text = str(cell).strip().strip("[]").replace("'", "").replace('"', "")
    if not text:
        return []
    seen: list[str] = []
    for part in text.split(","):
        tok = part.strip()
        if tok and tok not in seen:
            seen.append(tok)
    return seen


def build_multihot(df: pd.DataFrame, min_freq: int) -> pd.DataFrame:
    """Create multi-hot binary columns for multi-label metadata fields."""
    parts: list[pd.DataFrame] = []
    for col in MULTI_LABEL_COLS:
        if col not in df.columns:
            continue
        prefix = "genre" if col.lower() == "genres" else "cat"
        counts: dict[str, int] = {}
        parsed_rows: list[list[str]] = []
        for val in df[col]:
            toks = parse_tokens(val)
            parsed_rows.append(toks)
            for t in toks:
                counts[t] = counts.get(t, 0) + 1

        kept = sorted([t for t, c in counts.items() if c >= min_freq])
        idx_map = {t: i for i, t in enumerate(kept)}
        mat = np.zeros((len(df), len(kept)), dtype=np.float32)
        for r_idx, toks in enumerate(parsed_rows):
            for t in toks:
                c_idx = idx_map.get(t)
                if c_idx is not None:
                    mat[r_idx, c_idx] = 1.0
        parts.append(
            pd.DataFrame(mat, index=df.index, columns=[f"{prefix}_{t}" for t in kept])
        )
    if not parts:
        return pd.DataFrame(index=df.index)
    return pd.concat(parts, axis=1)


def prepare_clustering_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build a scaled numeric + multi-hot feature matrix from pre-release columns."""
    drop_set = EXCLUDE_COLS | set(MULTI_LABEL_COLS)
    base_cols = [c for c in df.columns if c not in drop_set]

    num_df = df[base_cols].copy()
    for c in base_cols:
        if pd.api.types.is_bool_dtype(num_df[c].dtype):
            num_df[c] = num_df[c].astype(float)
        elif not pd.api.types.is_numeric_dtype(num_df[c].dtype):
            num_df[c] = pd.to_numeric(num_df[c], errors="coerce")

    binary_cols = [
        c for c in base_cols if set(num_df[c].dropna().unique()).issubset({0.0, 1.0})
    ]
    cont_cols = [c for c in base_cols if c not in binary_cols]

    if cont_cols:
        medians = num_df[cont_cols].median()
        num_df[cont_cols] = num_df[cont_cols].fillna(medians)
        scaler = StandardScaler()
        num_df[cont_cols] = scaler.fit_transform(num_df[cont_cols])

    if binary_cols:
        num_df[binary_cols] = num_df[binary_cols].fillna(0.0)

    mhe_df = build_multihot(df, min_freq=MIN_TOKEN_FREQ)
    feat_df = pd.concat([num_df, mhe_df], axis=1)
    return feat_df.to_numpy(dtype=np.float32), list(feat_df.columns)


def extract_top_cluster_tags(
    df: pd.DataFrame,
    labels: np.ndarray,
    top_k: int = TOP_TAGS_PER_CLUSTER,
) -> pd.DataFrame:
    """Compute top genres and categories per cluster with within-cluster share and lift."""
    rows: list[dict[str, float | int | str]] = []
    total_n = len(df)
    label_series = pd.Series(labels, index=df.index)

    for col, tag_type in [("Genres", "genre"), ("Categories", "category")]:
        if col not in df.columns:
            continue

        row_tokens = df[col].apply(parse_tokens)
        overall_counts: dict[str, int] = {}
        for toks in row_tokens:
            for t in toks:
                overall_counts[t] = overall_counts.get(t, 0) + 1

        for cl_id in sorted(np.unique(labels)):
            mask = (label_series == cl_id).to_numpy()
            cl_n = int(mask.sum())
            if cl_n == 0:
                continue

            cl_counts: dict[str, int] = {}
            for toks in row_tokens.iloc[mask]:
                for t in toks:
                    cl_counts[t] = cl_counts.get(t, 0) + 1

            ranked = sorted(
                cl_counts.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[:top_k]

            for rank, (tok, cnt) in enumerate(ranked, start=1):
                cl_share = cnt / cl_n
                overall_share = overall_counts.get(tok, 0) / max(total_n, 1)
                lift = (cl_share / overall_share) if overall_share > 0 else 0.0
                rows.append(
                    {
                        "cluster": int(cl_id),
                        "tag_type": tag_type,
                        "rank": rank,
                        "tag": tok,
                        "count_in_cluster": int(cnt),
                        "share_in_cluster_pct": round(cl_share * 100, 2),
                        "overall_share_pct": round(overall_share * 100, 2),
                        "lift": round(float(lift), 2),
                    }
                )

    return pd.DataFrame(rows)


def plot_k_diagnostics(k_df: pd.DataFrame, chosen_k: int, out_path: Path) -> None:
    """Save a two-panel inertia (elbow) and sample silhouette diagnostic plot."""
    fig, (ax_in, ax_sil) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    ax_in.plot(
        k_df["k"],
        k_df["inertia"],
        marker="o",
        color="#1f77b4",
        linewidth=2.0,
    )
    ax_in.axvline(chosen_k, color="#2ca02c", linestyle="--", linewidth=1.2, label=f"Selected k={chosen_k}")
    ax_in.set_title("MiniBatchKMeans Inertia (Elbow)", fontsize=11, fontweight="bold")
    ax_in.set_xlabel("Number of Clusters (k)")
    ax_in.set_ylabel("Inertia")
    ax_in.grid(True, linestyle=":", alpha=0.5)
    ax_in.legend(loc="upper right", frameon=True)

    ax_sil.plot(
        k_df["k"],
        k_df["silhouette_sample"],
        marker="s",
        color="#d95f02",
        linewidth=2.0,
    )
    ax_sil.axvline(chosen_k, color="#2ca02c", linestyle="--", linewidth=1.2, label=f"Selected k={chosen_k}")
    ax_sil.set_title("Sample Silhouette Score Across k", fontsize=11, fontweight="bold")
    ax_sil.set_xlabel("Number of Clusters (k)")
    ax_sil.set_ylabel("Silhouette Score")
    ax_sil.grid(True, linestyle=":", alpha=0.5)
    ax_sil.legend(loc="best", frameon=True)

    fig.suptitle(
        f"Steam Catalog Clustering Diagnostics (n={k_df['n_rows'].iloc[0]:,})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_cluster_profiles(profile_df: pd.DataFrame, k: int, out_path: Path) -> None:
    """Save a two-panel visual summary of cluster hit rates and catalog traits."""
    clusters = [f"C{int(idx)}" for idx in profile_df.index]
    x = np.arange(len(clusters))

    fig, (ax_hit, ax_share) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    hit_pct = profile_df["high_ownership"] * 100 if "high_ownership" in profile_df.columns else pd.Series(0.0, index=profile_df.index)
    bars = ax_hit.bar(x, hit_pct, color="#2ca02c", alpha=0.85, width=0.55)
    ax_hit.set_title("High-Ownership (>=100k) Rate by Cluster", fontsize=11, fontweight="bold")
    ax_hit.set_xticks(x)
    ax_hit.set_xticklabels(clusters)
    ax_hit.set_ylabel("High-Ownership Rate (%)", color="#2ca02c")
    ax_hit.grid(True, axis="y", linestyle=":", alpha=0.5)

    for bar, val in zip(bars, hit_pct):
        ax_hit.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(hit_pct) * 0.02,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e6b1e",
        )

    if "log_price" in profile_df.columns:
        ax_price = ax_hit.twinx()
        ax_price.plot(
            x,
            profile_df["log_price"],
            color="#1f77b4",
            marker="o",
            linewidth=2.0,
            label="Mean log1p(Price)",
        )
        ax_price.set_ylabel("Mean log1p(Price)", color="#1f77b4")
        ax_price.tick_params(axis="y", colors="#1f77b4")

    share_pct = profile_df["share_pct"]
    s_bars = ax_share.bar(x, share_pct, color="#4c78a8", alpha=0.85, width=0.55, label="Catalog Share (%)")
    ax_share.set_title("Catalog Share & Mean Languages by Cluster", fontsize=11, fontweight="bold")
    ax_share.set_xticks(x)
    ax_share.set_xticklabels(clusters)
    ax_share.set_ylabel("Catalog Share (%)", color="#4c78a8")
    ax_share.grid(True, axis="y", linestyle=":", alpha=0.5)

    for bar, val in zip(s_bars, share_pct):
        ax_share.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(share_pct) * 0.02,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#2b4c7e",
        )

    if "language_count" in profile_df.columns:
        ax_lang = ax_share.twinx()
        ax_lang.plot(
            x,
            profile_df["language_count"],
            color="#d95f02",
            marker="s",
            linewidth=2.0,
            label="Mean Languages",
        )
        ax_lang.set_ylabel("Mean Language Count", color="#d95f02")
        ax_lang.tick_params(axis="y", colors="#d95f02")

    fig.suptitle(f"Steam Catalog Archetypes (MiniBatchKMeans, k={k})", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    if not MODEL_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_CSV_PATH}. Run clean_dataset.py first."
        )

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODEL_CSV_PATH, low_memory=False)
    X_cluster, _ = prepare_clustering_matrix(df)
    eda_df = pd.read_csv(EDA_CSV_PATH, low_memory=False) if EDA_CSV_PATH.exists() else None

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        with redirect_stdout(report_file):
            print(f"Loaded {len(df):,} games -> clustering matrix: {X_cluster.shape}\n")
            print("--- Evaluating Candidate Cluster Counts (MiniBatchKMeans) ---")

            rng = np.random.default_rng(RANDOM_STATE)
            sample_n = min(SILHOUETTE_SAMPLE_SIZE, len(X_cluster))
            sample_idx = rng.choice(len(X_cluster), size=sample_n, replace=False)

            k_rows = []
            for k in K_CANDIDATES:
                km = MiniBatchKMeans(
                    n_clusters=k,
                    batch_size=4096,
                    n_init=10,
                    random_state=RANDOM_STATE,
                )
                labels = km.fit_predict(X_cluster)
                sil = silhouette_score(X_cluster[sample_idx], labels[sample_idx])
                k_rows.append(
                    {
                        "k": k,
                        "n_rows": int(len(df)),
                        "inertia": round(float(km.inertia_), 1),
                        "silhouette_sample": round(float(sil), 4),
                    }
                )
                print(
                    f"k={k}: inertia={km.inertia_:.1f} | "
                    f"silhouette(sample={sample_n})={sil:.4f}"
                )

            k_df = pd.DataFrame(k_rows)
            k_df.to_csv(CSV_DIR / "k_selection_metrics.csv", index=False)
            plot_k_diagnostics(k_df, DEFAULT_K, K_PLOT_PATH)

            final_km = MiniBatchKMeans(
                n_clusters=DEFAULT_K,
                batch_size=4096,
                n_init=10,
                random_state=RANDOM_STATE,
            )
            cluster_labels = final_km.fit_predict(X_cluster)

            assignments = pd.DataFrame({"cluster": cluster_labels})
            if "AppID" in df.columns:
                assignments.insert(0, "AppID", df["AppID"])
            if "Name" in df.columns:
                assignments.insert(1, "Name", df["Name"])
            assignments.to_csv(CSV_DIR / f"cluster_assignments_k{DEFAULT_K}.csv", index=False)

            profile_source = df.copy()
            profile_source["cluster"] = cluster_labels
            if "high_ownership" in profile_source.columns:
                profile_source["high_ownership"] = pd.to_numeric(
                    profile_source["high_ownership"], errors="coerce"
                )
            if eda_df is not None and len(eda_df) == len(profile_source):
                for col in ["owners_min", "owners_max", "Peak CCU", "Positive", "Negative"]:
                    if col in eda_df.columns and col not in profile_source.columns:
                        profile_source[col] = pd.to_numeric(eda_df[col], errors="coerce")

            summary_cols = [
                c
                for c in [
                    "high_ownership",
                    "is_free",
                    "log_price",
                    "release_year",
                    "DLC count",
                    "Achievements",
                    "language_count",
                    "platform_count",
                    "owners_min",
                    "Peak CCU",
                ]
                if c in profile_source.columns
            ]

            sizes = profile_source["cluster"].value_counts().sort_index()
            shares = (sizes / len(profile_source) * 100).round(2)
            means_df = profile_source.groupby("cluster")[summary_cols].mean().round(3)
            profile_df = pd.concat(
                [sizes.rename("count"), shares.rename("share_pct"), means_df], axis=1
            )
            profile_df.to_csv(CSV_DIR / f"cluster_profiles_k{DEFAULT_K}.csv")
            plot_cluster_profiles(profile_df, DEFAULT_K, PROFILE_PLOT_PATH)

            top_tags_df = extract_top_cluster_tags(df, cluster_labels, top_k=TOP_TAGS_PER_CLUSTER)
            top_tags_df.to_csv(CSV_DIR / f"cluster_top_tags_k{DEFAULT_K}.csv", index=False)

            print(f"\n--- Cluster Profiles (k={DEFAULT_K}) ---")
            print(profile_df.to_string())

            print(f"\n--- Top Genres & Categories per Cluster (Top {TOP_TAGS_PER_CLUSTER}) ---")
            for cl_id in sorted(np.unique(cluster_labels)):
                sub = top_tags_df[top_tags_df["cluster"] == cl_id]
                print(f"\nCluster {cl_id}:")
                for t_type in ["genre", "category"]:
                    t_sub = sub[sub["tag_type"] == t_type]
                    if not t_sub.empty:
                        formatted = ", ".join(
                            f"{r['tag']} ({r['share_in_cluster_pct']}%, lift={r['lift']})"
                            for _, r in t_sub.iterrows()
                        )
                        print(f"  {t_type.capitalize()}s: {formatted}")

            print(f"\nSaved CSVs to:      {CSV_DIR.resolve()}")
            print(f"Saved artifacts to: {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
