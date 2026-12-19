"""Shared paths, feature lists and helpers so every script uses the same definitions (no copy-paste drift)."""
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
EDA_CSV = DATASETS_DIR / "games_clean_eda.csv"
MODEL_CSV = DATASETS_DIR / "games_clean_model.csv"
SPLIT_DIR = DATASETS_DIR / "processed_split"
MODEL_OUT = DATASETS_DIR / "model_outputs"
CLUSTER_OUT = DATASETS_DIR / "cluster_outputs"
RULES_OUT = DATASETS_DIR / "rules_outputs"
RANDOM_STATE = 42
OWNER_THRESHOLD = 100_000

# Pre-release features only (known before launch). Everything else is excluded on purpose:
#   post-release: Peak CCU, Positive, Negative, Recommendations, playtime, Score rank, User score, Metacritic, Tags
#   store state:  Discount, Last updated, Notes   |  grows after launch: DLC count, Achievements
#   time shift:   release_year (test years lie outside the training range)
NUM_FEATS = [
    "log_price", "is_free", "required_age", "Windows", "Mac", "Linux",
    "language_count", "full_audio_lang_count", "screenshot_count", "movie_count",
    "genre_count", "category_count", "desc_words",
    "has_website", "has_support_url", "has_support_email",
    "release_month", "release_quarter",
    "dev_prev_games", "dev_hit_rate", "dev_is_new",
    "pub_prev_games", "pub_hit_rate", "pub_is_new", "self_published",
]
HISTORY_FEATS = ["dev_prev_games", "dev_hit_rate", "dev_is_new", "pub_prev_games", "pub_hit_rate", "pub_is_new", "self_published"]
BINARY_FEATS = ["is_free", "Windows", "Mac", "Linux", "has_website", "has_support_url", "has_support_email",
                "dev_is_new", "pub_is_new", "self_published"]   # explicit: everything else in NUM_FEATS is scaled
# Store categories that Valve assigns/enables AFTER a game proves itself (outcomes, not pre-release choices) -> excluded.
# Verified: Trading Cards are enabled only once a game hits a sales / "confidence" threshold. The others are Valve-run programs or
# auto-assigned platform labels (judgement call, documented in the report).
EXCLUDE_CATEGORIES = {"Steam Trading Cards", "SteamVR Collectibles", "Valve Anti-Cheat enabled",
                      "Remote Play on Phone", "Remote Play on Tablet", "Remote Play on TV"}
CLUSTER_NUM_COLS = ["log_price", "is_free", "language_count", "full_audio_lang_count", "Windows", "Mac", "Linux",
                    "genre_count", "screenshot_count", "movie_count", "desc_words", "has_website"]


def parse_tokens(cell: object) -> list[str]:
    """'Action,Indie' or "['Action', 'Indie']" -> ['Action', 'Indie'] (unique, order kept)."""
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
