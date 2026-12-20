"""Shared advisor logic (used by recommend_for_game.py and app.py).
Every number it shows comes from a saved artifact of the pipeline: the trained Logistic Regression, the fitted K-Means,
the segment profiles and the mined rules. Nothing is typed in by hand."""
import copy
import joblib
import numpy as np
import pandas as pd
from pipeline_common import *

ART = MODEL_OUT / "artifacts"
DEFAULT_GAME = dict(
    price=9.99,
    month=9,
    required_age=0,
    windows=1,
    mac=0,
    linux=0,
    language_count=5,
    audio_count=1,
    screenshots=10,
    movies=2,
    desc_words=200,
    has_website=1,
    has_support_url=1,
    has_support_email=1,
    genres=["Indie"],
    categories=["Single-player"],
    dev_games=0,
    dev_hits=0,
    self_published=1,
    pub_games=0,
    pub_hits=0,
)

# Categories that alter core game mode/scope or hardware/platform support rather than routine pre-release polish.
EXCLUDED_WHATIF_CATEGORIES = {
    "Multi-player",
    "Online PvP",
    "Online Co-op",
    "Co-op",
    "LAN PvP",
    "LAN Co-op",
    "Shared/Split Screen",
    "DualSense Controller Support",
    "Tracked Controller Support",
    "Includes Source SDK",
    "Steam Timeline",
    "VR Support",
    "VR Only",
    "VR Supported",
    "Commentary available",
    "Steam Workshop",
    "Captions available",
    "In-App Purchases",
    "Valve Anti-Cheat enabled",
}


def required_files() -> list:
    return [
        SPLIT_DIR / "preprocessor.joblib",
        ART / "logistic_regression.joblib",
        CLUSTER_OUT / "artifacts" / "cluster_model.joblib",
        CLUSTER_OUT / "csv" / "cluster_profiles.csv",
        MODEL_OUT / "csv" / "test_predictions.csv",
    ]


def load_artifacts() -> dict:
    missing = [p for p in required_files() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Run the pipeline first (main.py or scripts 1-7). Missing:\n"
            + "\n".join(f"  - {p}" for p in missing)
        )
    rules_p = RULES_OUT / "csv" / "high_ownership_rules.csv"
    return dict(
        prep=joblib.load(SPLIT_DIR / "preprocessor.joblib"),
        lr=joblib.load(ART / "logistic_regression.joblib"),
        cl=joblib.load(CLUSTER_OUT / "artifacts" / "cluster_model.joblib"),
        profiles=pd.read_csv(CLUSTER_OUT / "csv" / "cluster_profiles.csv", index_col=0),
        rules=pd.read_csv(rules_p) if rules_p.exists() else pd.DataFrame(),
        ref=np.sort(
            pd.read_csv(MODEL_OUT / "csv" / "test_predictions.csv")["Logistic Regression"].to_numpy()
        ),
    )


def _numeric(game: dict) -> dict:
    ng, nc = len(game["genres"]), len(game["categories"])
    dn, dh = game["dev_games"], game["dev_hits"]
    pn, ph = (dn, dh) if game["self_published"] else (game["pub_games"], game["pub_hits"])
    return {
        "log_price": np.log1p(game["price"]),
        "is_free": int(game["price"] == 0),
        "required_age": game["required_age"],
        "Windows": game["windows"],
        "Mac": game["mac"],
        "Linux": game["linux"],
        "language_count": game["language_count"],
        "full_audio_lang_count": game["audio_count"],
        "screenshot_count": game["screenshots"],
        "movie_count": game["movies"],
        "genre_count": ng,
        "category_count": nc,
        "desc_words": game["desc_words"],
        "has_website": game["has_website"],
        "has_support_url": game["has_support_url"],
        "has_support_email": game["has_support_email"],
        "release_month": game["month"],
        "release_quarter": (game["month"] - 1) // 3 + 1,
        "dev_prev_games": dn,
        "dev_hit_rate": dh / dn if dn else 0.0,
        "dev_is_new": int(dn == 0),
        "pub_prev_games": pn,
        "pub_hit_rate": ph / pn if pn else 0.0,
        "pub_is_new": int(pn == 0),
        "self_published": int(game["self_published"]),
    }


def encode(game: dict, prep: dict) -> pd.DataFrame:
    """Encode one game exactly like split_and_encode.py did (train medians, train scaler, train vocabulary)."""
    row = pd.DataFrame([_numeric(game)])[prep["num_feats"]].astype(float)
    sc = prep["scale_cols"]
    row[sc] = prep["scaler"].transform(row[sc].fillna(prep["medians"]))
    g = pd.DataFrame([{f"genre_{t}": int(t in game["genres"]) for t in prep["genre_tokens"]}])
    c = pd.DataFrame([{f"cat_{t}": int(t in game["categories"]) for t in prep["cat_tokens"]}])
    return pd.concat([row, g, c], axis=1)[prep["feature_columns"]]


def score(game: dict, A: dict) -> tuple[float, float]:
    """(model score, percentile among the newest games). The score is a RANKING signal, not a calibrated probability
    (class_weight='balanced' inflates it), so we also report where it falls among real games."""
    s = float(A["lr"].predict_proba(encode(game, A["prep"]))[0, 1])
    return s, float((A["ref"] <= s).mean() * 100)


def assign_segment(game: dict, A: dict) -> int:
    cl, nums = A["cl"], _numeric(game)
    mp = {"Windows": "Windows", "Mac": "Mac", "Linux": "Linux"}
    v = []
    for c in cl["columns"]:
        v.append(
            float(int(c[6:] in game["genres"]))
            if c.startswith("genre_")
            else float(nums.get(mp.get(c, c), 0))
        )
    return int(cl["km"].predict(cl["scaler"].transform(pd.DataFrame([v], columns=cl["columns"])))[0])


def game_items(game: dict) -> set[str]:
    items = {f"genre:{g}" for g in game["genres"]} | {f"cat:{c}" for c in game["categories"]}
    items.add("trait:free_to_play" if game["price"] == 0 else "trait:paid_game")
    if game["windows"] + game["mac"] + game["linux"] >= 2:
        items.add("trait:multi_platform")
    if game.get("has_website"):
        items.add("trait:has_website")
    if game.get("has_support_url") or game.get("has_support_email"):
        items.add("trait:has_support")
    if game.get("movies", 0) > 0:
        items.add("trait:has_movies")
    if game.get("screenshots", 0) >= 5:
        items.add("trait:has_screenshots")
    if game.get("language_count", 1) >= 4:
        items.add("trait:multi_lang")
    return items


def _parse_antecedents(raw: object) -> list[str]:
    text = str(raw).strip()
    for ch in ["frozenset(", ")", "{", "}", "[", "]", "'", '"']:
        text = text.replace(ch, "")
    return [tok.strip() for tok in text.split(",") if tok.strip()]


def _diversify_rules(
    df: pd.DataFrame,
    top: int = 5,
    max_per_antecedent: int = 1,
    max_per_item: int = 2,
) -> pd.DataFrame:
    if df.empty or top <= 0:
        return df.head(max(0, top))

    ant_counts: dict[str, int] = {}
    item_counts: dict[str, int] = {}
    selected: list = []

    for idx, row in df.iterrows():
        ant_key = str(row.get("antecedents_str", "")).strip()
        items = _parse_antecedents(ant_key)

        if ant_counts.get(ant_key, 0) >= max_per_antecedent:
            continue
        if any(item_counts.get(tok, 0) >= max_per_item for tok in items):
            continue

        selected.append(idx)
        ant_counts[ant_key] = ant_counts.get(ant_key, 0) + 1
        for tok in set(items):
            item_counts[tok] = item_counts.get(tok, 0) + 1

        if len(selected) >= top:
            break

    if len(selected) < top:
        for idx in df.index:
            if idx not in selected:
                selected.append(idx)
                if len(selected) >= top:
                    break

    return df.loc[selected]


def matching_rules(
    game: dict,
    A: dict,
    top: int = 5,
    min_antecedents: int = 1,
    diversify: bool = False,
) -> pd.DataFrame:
    r = A["rules"]
    if r is None or r.empty or "antecedents_str" not in r.columns:
        return pd.DataFrame()

    have = game_items(game)
    parsed_ants = r["antecedents_str"].apply(_parse_antecedents)

    req_ants = max(1, int(min_antecedents))
    exact_mask = parsed_ants.apply(
        lambda ant: len(ant) >= req_ants and set(ant).issubset(have)
    )
    matched = r[exact_mask].copy()
    if matched.empty:
        return pd.DataFrame()

    sort_cols = [c for c in ["lift", "confidence", "support"] if c in matched.columns]
    matched = matched.sort_values(sort_cols, ascending=False)

    if diversify:
        return _diversify_rules(matched, top=top, max_per_antecedent=1, max_per_item=2)
    return matched.head(top)


def what_if(
    game: dict,
    A: dict,
    top: int = 5,
    excluded_changes: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Re-score the game with one realistic change at a time, excluding temporarily dismissed suggestions.
    Every suggestion shows the model-implied effect on the game's rank. This is an ASSOCIATION learned
    from past games, not proof that the change causes more owners."""
    blocked = set(excluded_changes or ())
    base_s, base_p = score(game, A)
    cands: list[tuple[str, str, dict]] = []  # (bucket, label, variant_game)

    def variant(**kw) -> dict:
        g = copy.deepcopy(game)
        g.update(kw)
        return g

    for key, label in [
        ("has_website", "add an official website"),
        ("has_support_url", "add a support URL"),
        ("has_support_email", "add a support email"),
    ]:
        if not game[key]:
            cands.append(("other", label, variant(**{key: 1})))
    if not game["mac"]:
        cands.append(("other", "add macOS support", variant(mac=1)))
    if not game["linux"]:
        cands.append(("other", "add Linux support", variant(linux=1)))
    cands.append((
        "other",
        f"support {game['language_count'] + 3} languages (now {game['language_count']})",
        variant(language_count=game["language_count"] + 3),
    ))
    if game["audio_count"] < 2:
        cands.append((
            "other",
            "add full voice-over in one more language",
            variant(audio_count=game["audio_count"] + 1),
        ))
    if game["screenshots"] < 10:
        cands.append(("other", "show at least 10 screenshots", variant(screenshots=10)))
    if game["movies"] < 2:
        cands.append(("other", "add at least 2 trailers", variant(movies=2)))
    if game["desc_words"] < 150:
        cands.append(("other", "write a fuller store description (150+ words)", variant(desc_words=150)))

    for p in [0.0, 4.99, 9.99, 14.99, 19.99]:
        if abs(p - game["price"]) > 1e-9:
            cands.append((
                "price",
                f"price it at ${p:.2f}" if p else "make it free-to-play",
                variant(price=p),
            ))

    existing_cats = set(game["categories"])
    for cat in A["prep"].get("cat_tokens", []):
        if (
            cat not in existing_cats
            and cat not in EXCLUDE_CATEGORIES
            and cat not in EXCLUDED_WHATIF_CATEGORIES
            and not str(cat).startswith("#")
        ):
            cands.append((
                "genre_cat",
                f"enable the '{cat}' store feature",
                variant(categories=list(game["categories"]) + [cat]),
            ))

    existing_genres = set(game["genres"])
    for genre in A["prep"].get("genre_tokens", []):
        if genre not in existing_genres and not str(genre).startswith("#"):
            cands.append((
                "genre_cat",
                f"add the '{genre}' genre",
                variant(genres=list(game["genres"]) + [genre]),
            ))

    scored: list[dict] = []
    for bucket, label, g in cands:
        if label in blocked:
            continue
        s, p = score(g, A)
        if p - base_p >= 1.0:
            scored.append({
                "bucket": bucket,
                "change": label,
                "new_score": s,
                "new_percentile": p,
                "gain_points": p - base_p,
            })

    scored.sort(key=lambda d: -d["gain_points"])

    best_price = [o for o in scored if o["bucket"] == "price"][:1]
    best_gc = [o for o in scored if o["bucket"] == "genre_cat"][:2]
    rest = [
        o
        for o in scored
        if o not in best_price and o not in best_gc
    ]

    picked = best_gc + best_price + rest
    trimmed = picked[:max(top, 0)]
    return sorted(trimmed, key=lambda d: -d["gain_points"])


def full_report(
    game: dict,
    A: dict,
    min_antecedents: int = 1,
    diversify_rules: bool = False,
    top_rules: int = 5,
) -> dict:
    s, p = score(game, A)
    seg = assign_segment(game, A)
    return dict(
        score=s,
        percentile=p,
        segment=seg,
        segment_row=A["profiles"].loc[seg],
        rules=matching_rules(
            game,
            A,
            top=top_rules,
            min_antecedents=min_antecedents,
            diversify=diversify_rules,
        ),
        advice=what_if(game, A),
    )
