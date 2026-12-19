# DS341 Data Mining: Predicting and Segmenting Steam Games

Team: Muhammad Bilal Yasin (2024367), Usama Mehmood (2024652). Instructor: Dr. Ayaz Umer.

Question: from information known **before release**, can we predict whether a Steam game reaches 100,000+ owners (SteamSpy estimate), what kinds of games exist, and which genre/category combinations go with success?

## Run
1. `pip install -r requirements.txt`
2. Put the Kaggle file at `Datasets/games.csv` (https://www.kaggle.com/datasets/fronkongames/steam-games-dataset). Our regional price columns, if merged, must start with `price_` or `ratio_`.
3. `python main.py` (launcher) and click **Run Full Batch Pipeline**, or run the scripts in `scripts/` in order:

| # | Script | What it does |
|---|---|---|
| 1 | `clean_dataset.py` | dedupe; drop `0 - 0` owner rows and unreleased games; target `high_ownership`; pre-release features incl. time-aware developer/publisher history; writes an EDA csv and a whitelisted model csv |
| 2 | `split_and_encode.py` | chronological split (newest 20% = test); scaler, medians, vocabulary fitted on train only and saved |
| 3 | `train_models.py` | majority baseline, Logistic Regression, Decision Tree, Random Forest, Gaussian NB, KNN; time-series CV; importances; ablation |
| 4 | `evaluate_thresholds.py` | decision threshold chosen on a **validation** slice (last 20% of train), test reported once |
| 5 | `plot_thresholds.py` | PR curves, confusion matrices, feature importance |
| 6 | `cluster_games.py` | K-Means, k chosen by silhouette; PCA plot; Ward hierarchical cross-check; saves the fitted model |
| 7 | `mine_rules.py` | FP-Growth rules on genres, categories, tags and traits |
| 8 | `recommend_for_game.py` | console advisor (also in the web app) |
| - | `eda.py` | EDA plots; post-release correlation chart (why those columns are excluded) |

Web app: `streamlit run app.py` (or the launcher's "Open Web App" button). Four tabs: Advisor, Segments, Rules, Model results. It runs locally.

## Key design choices
- **No leakage:** models only see the whitelist `NUM_FEATS` in `scripts/pipeline_common.py`. Post-release columns (Peak CCU, reviews, playtime, Metacritic, score rank), Tags, store-state columns (Discount) and columns that grow after launch (DLC count, Achievements) are excluded. `release_year` is excluded because test years lie outside the training range.
- **Time-based split** and a time-series CV; a majority-class baseline for every comparison; F1, precision/recall, PR-AUC, ROC-AUC, confusion matrices (accuracy alone is misleading with ~80% in one class).
- **Developer/publisher history** counts only games released strictly before each game.
- **Advisor:** the score is a ranking signal (class-balanced model), shown with its percentile among real recent games. Suggestions are model re-scores with one change at a time; rules are co-occurrence, not causation.
- **Not used (and why):** SVM (kernel SVM is too slow on 100k+ rows; a linear SVM would duplicate logistic regression), distillation (no deployment-size problem), PCA before classifiers (loses interpretability; PCA is only used to plot clusters), full-data hierarchical clustering (O(n^2) distance matrix; used on a 3,000 sample as a cross-check).

## Limitations / ethics
Data is about games, not players (low privacy risk). Owner counts are estimates in ranges. English-language and popular games are over-represented, and a model trained on past hits can disadvantage new or unconventional developers (`dev_is_new` has no track record), so it must not be used to judge small studios. Newer games have had less time to gather owners, which lowers test hit rates. Regional prices exist only for a sample of games, so they are analysed as a subset.

## Team contributions
| Member | Contribution |
|---|---|
| Muhammad Bilal Yasin | (fill in) |
| Usama Mehmood | (fill in) |
