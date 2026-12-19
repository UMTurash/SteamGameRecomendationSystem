"""Shared advisor logic (used by recommend_for_game.py and app.py).
Every number it shows comes from a saved artifact of the pipeline: the trained Logistic Regression, the fitted K-Means,
the segment profiles and the mined rules. Nothing is typed in by hand."""
import copy
import joblib
import numpy as np
import pandas as pd
from pipeline_common import *

ART = MODEL_OUT / "artifacts"
DEFAULT_GAME = dict(price=9.99, month=9, required_age=0, windows=1, mac=0, linux=0, language_count=5, audio_count=1, screenshots=10,
                    movies=2, desc_words=200, has_website=1, has_support_url=1, has_support_email=1, genres=["Indie"], categories=["Single-player"],
                    dev_games=0, dev_hits=0, self_published=1, pub_games=0, pub_hits=0)


def required_files() -> list:
    return [SPLIT_DIR / "preprocessor.joblib", ART / "logistic_regression.joblib", CLUSTER_OUT / "artifacts" / "cluster_model.joblib",
            CLUSTER_OUT / "csv" / "cluster_profiles.csv", MODEL_OUT / "csv" / "test_predictions.csv"]


def load_artifacts() -> dict:
    missing = [p for p in required_files() if not p.exists()]
    if missing:
        raise FileNotFoundError("Run the pipeline first (main.py or scripts 1-7). Missing:\n" + "\n".join(f"  - {p}" for p in missing))
    rules_p = RULES_OUT / "csv" / "high_ownership_rules.csv"
    return dict(prep=joblib.load(SPLIT_DIR / "preprocessor.joblib"), lr=joblib.load(ART / "logistic_regression.joblib"),
                cl=joblib.load(CLUSTER_OUT / "artifacts" / "cluster_model.joblib"),
                profiles=pd.read_csv(CLUSTER_OUT / "csv" / "cluster_profiles.csv", index_col=0),
                rules=pd.read_csv(rules_p) if rules_p.exists() else pd.DataFrame(),
                ref=np.sort(pd.read_csv(MODEL_OUT / "csv" / "test_predictions.csv")["Logistic Regression"].to_numpy()))


def _numeric(game: dict) -> dict:
    ng, nc = len(game["genres"]), len(game["categories"])
    dn, dh = game["dev_games"], game["dev_hits"]
    pn, ph = (dn, dh) if game["self_published"] else (game["pub_games"], game["pub_hits"])
    return {"log_price": np.log1p(game["price"]), "is_free": int(game["price"] == 0), "required_age": game["required_age"],
            "Windows": game["windows"], "Mac": game["mac"], "Linux": game["linux"], "language_count": game["language_count"],
            "full_audio_lang_count": game["audio_count"], "screenshot_count": game["screenshots"], "movie_count": game["movies"],
            "genre_count": ng, "category_count": nc, "desc_words": game["desc_words"], "has_website": game["has_website"],
            "has_support_url": game["has_support_url"], "has_support_email": game["has_support_email"],
            "release_month": game["month"], "release_quarter": (game["month"] - 1) // 3 + 1,
            "dev_prev_games": dn, "dev_hit_rate": dh / dn if dn else 0.0, "dev_is_new": int(dn == 0),
            "pub_prev_games": pn, "pub_hit_rate": ph / pn if pn else 0.0, "pub_is_new": int(pn == 0),
            "self_published": int(game["self_published"])}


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
        v.append(float(int(c[6:] in game["genres"])) if c.startswith("genre_") else float(nums.get(mp.get(c, c), 0)))
    return int(cl["km"].predict(cl["scaler"].transform(pd.DataFrame([v], columns=cl["columns"])))[0])


def game_items(game: dict) -> set[str]:
    items = {f"genre:{g}" for g in game["genres"]} | {f"cat:{c}" for c in game["categories"]}
    items.add("trait:free_to_play" if game["price"] == 0 else "trait:paid_game")
    if game["windows"] + game["mac"] + game["linux"] >= 2:
        items.add("trait:multi_platform")
    return items


def matching_rules(game: dict, A: dict, top: int = 5) -> pd.DataFrame:
    r = A["rules"]
    if r.empty:
        return r
    have = game_items(game)
    ok = r["antecedents_str"].apply(lambda s: all(x.strip() in have for x in str(s).split(",")))
    return r[ok].sort_values("lift", ascending=False).head(top)


def what_if(game: dict, A: dict, top: int = 5) -> list[dict]:
    """Re-score the game with one realistic change at a time. Every suggestion shows the model-implied effect on the
    game's rank. This is an ASSOCIATION learned from past games, not proof that the change causes more owners."""
    base_s, base_p = score(game, A)
    cands: list[tuple[str, dict]] = []

    def variant(**kw) -> dict:
        g = copy.deepcopy(game); g.update(kw); return g

    for key, label in [("has_website", "add an official website"), ("has_support_url", "add a support URL"), ("has_support_email", "add a support email")]:
        if not game[key]:
            cands.append((label, variant(**{key: 1})))
    if not game["mac"]: cands.append(("add macOS support", variant(mac=1)))
    if not game["linux"]: cands.append(("add Linux support", variant(linux=1)))
    cands.append((f"support {game['language_count'] + 3} languages (now {game['language_count']})", variant(language_count=game["language_count"] + 3)))
    if game["audio_count"] < 2: cands.append(("add full voice-over in one more language", variant(audio_count=game["audio_count"] + 1)))
    if game["screenshots"] < 10: cands.append(("show at least 10 screenshots", variant(screenshots=10)))
    if game["movies"] < 2: cands.append(("add at least 2 trailers", variant(movies=2)))
    if game["desc_words"] < 150: cands.append(("write a fuller store description (150+ words)", variant(desc_words=150)))
    for p in [0.0, 4.99, 9.99, 14.99, 19.99]:
        if abs(p - game["price"]) > 1e-9:
            cands.append((f"price it at ${p:.2f}" if p else "make it free-to-play", variant(price=p)))
    for cat in A["prep"]["cat_tokens"]:
        if cat not in game["categories"]:
            cands.append((f"enable the '{cat}' store feature", variant(categories=game["categories"] + [cat])))
    out = []
    for label, g in cands:
        s, p = score(g, A)
        if p - base_p >= 1.0:
            out.append(dict(change=label, new_score=s, new_percentile=p, gain_points=p - base_p))
    out.sort(key=lambda d: -d["gain_points"])
    is_price = lambda o: o["change"].startswith(("price it", "make it free"))
    best_price = [o for o in out if is_price(o)][:1]            # only the single best price option
    rest = [o for o in out if not is_price(o)]
    return sorted(rest[: max(top - len(best_price), 0)] + best_price, key=lambda d: -d["gain_points"])


def full_report(game: dict, A: dict) -> dict:
    s, p = score(game, A)
    seg = assign_segment(game, A)
    return dict(score=s, percentile=p, segment=seg, segment_row=A["profiles"].loc[seg], rules=matching_rules(game, A), advice=what_if(game, A))
