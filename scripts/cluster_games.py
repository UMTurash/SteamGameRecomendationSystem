"""Step 6: K-Means segmentation. k is CHOSEN by silhouette (+elbow shown), PCA for plotting, Ward hierarchical as cross-check.
Unsupervised: the hit label is used only AFTERWARDS to describe the segments. Saves the fitted K-Means + scaler for the advisor."""
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from pipeline_common import *

CSV_DIR, ART_DIR = CLUSTER_OUT / "csv", CLUSTER_OUT / "artifacts"
K_CANDIDATES = [3, 4, 5, 6, 7, 8]           # k=2 is usually a trivial free-vs-paid split
K_OVERRIDE = int(os.environ["K_OVERRIDE"]) if os.environ.get("K_OVERRIDE") else None
N_GENRE_DUMMIES = 12
SIL_SAMPLE = 20_000
report: list[str] = []


def say(s: str = "") -> None:
    print(s); report.append(s)


def main() -> None:
    if not MODEL_CSV.exists() or not EDA_CSV.exists():
        raise FileNotFoundError("Run clean_dataset.py first.")
    CSV_DIR.mkdir(parents=True, exist_ok=True); ART_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MODEL_CSV, low_memory=False)
    eda = pd.read_csv(EDA_CSV, low_memory=False)
    assert len(df) == len(eda), "model and EDA csv must have the same rows (re-run clean_dataset.py)"

    gcount: dict[str, int] = {}
    for v in df["Genres"]:
        for t in parse_tokens(v):
            gcount[t] = gcount.get(t, 0) + 1
    top_genres = [g for g, _ in sorted(gcount.items(), key=lambda kv: -kv[1])[:N_GENRE_DUMMIES]]
    genre_df = pd.DataFrame({f"genre_{g}": df["Genres"].apply(lambda v, g=g: int(g in parse_tokens(v))) for g in top_genres})
    X = pd.concat([df[CLUSTER_NUM_COLS].astype(float), genre_df], axis=1).fillna(0)
    cols = list(X.columns)
    scaler = StandardScaler().fit(X); Xs = scaler.transform(X)
    say(f"Clustering {len(X):,} games on {len(cols)} pre-release features")

    rng = np.random.default_rng(RANDOM_STATE)
    sidx = rng.choice(len(Xs), size=min(SIL_SAMPLE, len(Xs)), replace=False)
    rows = []
    for k in K_CANDIDATES:
        km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        rows.append(dict(k=k, inertia=round(float(km.inertia_), 1), silhouette=round(float(silhouette_score(Xs[sidx], km.labels_[sidx])), 4)))
        say(f"k={k}: inertia={rows[-1]['inertia']} silhouette={rows[-1]['silhouette']}")
    kdf = pd.DataFrame(rows); kdf.to_csv(CSV_DIR / "k_selection_metrics.csv", index=False)
    K = K_OVERRIDE or int(kdf.loc[kdf["silhouette"].idxmax(), "k"])
    say(f"Chosen k = {K} ({'override' if K_OVERRIDE else 'highest silhouette'})")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    ax[0].plot(kdf["k"], kdf["inertia"], "o-"); ax[0].axvline(K, c="green", ls="--"); ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(kdf["k"], kdf["silhouette"], "o-", c="crimson"); ax[1].axvline(K, c="green", ls="--"); ax[1].set(title="Silhouette (20k sample)", xlabel="k")
    plt.tight_layout(); plt.savefig(ART_DIR / "k_selection_diagnostics.png"); plt.close()

    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    labels = km.labels_
    joblib.dump(dict(km=km, scaler=scaler, columns=cols, k=K), ART_DIR / "cluster_model.joblib")
    pd.DataFrame({"AppID": df["AppID"], "Name": df["Name"], "cluster": labels}).to_csv(CSV_DIR / "cluster_assignments.csv", index=False)

    prof_src = df.copy(); prof_src["cluster"] = labels
    for c in ["release_year", "Peak CCU", "owners_min"]:
        if c in eda.columns:
            prof_src[c] = pd.to_numeric(eda[c], errors="coerce")      # descriptive only (post-release columns are never features)
    sizes = prof_src["cluster"].value_counts().sort_index()
    mean_cols = [c for c in ["high_ownership", "is_free", "log_price", "language_count", "screenshot_count", "movie_count", "Windows", "Mac", "Linux",
                             "genre_count", "desc_words", "dev_hit_rate", "release_year", "owners_min", "Peak CCU"] if c in prof_src.columns]
    prof = pd.concat([sizes.rename("count"), (sizes / len(prof_src) * 100).round(2).rename("share_pct"),
                      prof_src.groupby("cluster")["Price"].median().rename("median_price") if "Price" in prof_src.columns
                      else eda.assign(cluster=labels).groupby("cluster")["Price"].median().rename("median_price"),
                      prof_src.groupby("cluster")[mean_cols].mean().round(3)], axis=1)
    prof["top_genres"] = pd.Series({c: ", ".join(genre_df[labels == c].mean().sort_values(ascending=False).head(3).index.str.replace("genre_", "", regex=False)) for c in range(K)})
    prof.to_csv(CSV_DIR / "cluster_profiles.csv"); say("\nCluster profiles:\n" + prof.to_string())

    idx = rng.choice(len(Xs), size=min(15000, len(Xs)), replace=False)
    pca = PCA(n_components=2, random_state=RANDOM_STATE); Z = pca.fit_transform(Xs[idx])
    pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "cluster": labels[idx]}).to_csv(CSV_DIR / "pca_points.csv", index=False)
    plt.figure(figsize=(8, 6), dpi=150); sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=labels[idx], palette="tab10", s=8, alpha=.6)
    plt.title(f"K-Means segments in PCA space (2-D explains {pca.explained_variance_ratio_.sum():.1%} of variance)")
    plt.tight_layout(); plt.savefig(ART_DIR / "clusters_pca.png"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    (prof["high_ownership"] * 100).plot.bar(ax=ax[0], color="seagreen", title="Hit rate by segment (%)")
    prof["share_pct"].plot.bar(ax=ax[1], color="steelblue", title="Share of catalogue (%)")
    plt.tight_layout(); plt.savefig(ART_DIR / "cluster_profiles.png"); plt.close()

    # hierarchical cross-check on a small sample (full distance matrix of 100k+ points is infeasible)
    from scipy.cluster.hierarchy import dendrogram, linkage
    hs = rng.choice(len(Xs), size=min(3000, len(Xs)), replace=False)
    plt.figure(figsize=(12, 4), dpi=150); dendrogram(linkage(Xs[hs], method="ward"), truncate_mode="lastp", p=30, no_labels=True)
    plt.title("Ward dendrogram (3,000-game sample)"); plt.tight_layout(); plt.savefig(ART_DIR / "dendrogram.png"); plt.close()
    hl = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Xs[hs]).labels_
    say(f"\nHierarchical cross-check (n={len(hs)}): silhouette hier={silhouette_score(Xs[hs], hl):.3f} vs kmeans={silhouette_score(Xs[hs], labels[hs]):.3f} | ARI={adjusted_rand_score(labels[hs], hl):.3f}")
    (ART_DIR / "clustering_report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
