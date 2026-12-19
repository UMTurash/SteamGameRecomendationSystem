from pathlib import Path
import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_project_dir() -> Path:
    for candidate in [SCRIPT_DIR.parent, *SCRIPT_DIR.parents]:
        if (candidate / "Datasets").is_dir():
            return candidate
    return SCRIPT_DIR.parent


PROJECT_DIR = resolve_project_dir()
DATASETS_DIR = PROJECT_DIR / "Datasets"
MODEL_CSV_PATH = DATASETS_DIR / "games_clean_model.csv"
SPLIT_DIR = DATASETS_DIR / "processed_split"
MODEL_ARTIFACTS_DIR = DATASETS_DIR / "model_outputs" / "artifacts"
CLUSTER_CSV_DIR = DATASETS_DIR / "cluster_outputs" / "csv"
RULES_CSV_DIR = DATASETS_DIR / "rules_outputs" / "csv"

LOGREG_PATH = MODEL_ARTIFACTS_DIR / "logistic_regression.joblib"
FEATURE_COLS_PATH = MODEL_ARTIFACTS_DIR / "feature_columns.joblib"
CLUSTER_PROFILES_PATH = CLUSTER_CSV_DIR / "cluster_profiles_k5.csv"
HIGH_OWN_RULES_PATH = RULES_CSV_DIR / "high_ownership_rules.csv"
ASSOC_RULES_PATH = RULES_CSV_DIR / "association_rules.csv"


def prompt_str(label: str, default: str) -> str:
    raw = input(f"{label} [{default}]: ").strip()
    return raw if raw else default


def prompt_float(label: str, default: float) -> float:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"  Invalid number '{raw}', using default {default}.")
        return default


def prompt_int(label: str, default: int) -> int:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        print(f"  Invalid integer '{raw}', using default {default}.")
        return default


def prompt_bool(label: str, default: bool) -> bool:
    hint = "y/n"
    default_str = "y" if default else "n"
    raw = input(f"{label} ({hint}) [{default_str}]: ").strip().lower()
    if not raw:
        return default
    if raw in {"y", "yes", "1", "true"}:
        return True
    if raw in {"n", "no", "0", "false"}:
        return False
    print(f"  Unrecognized input '{raw}', using default {default_str}.")
    return default


def get_available_options(feature_cols: list[str], prefix: str) -> list[str]:
    """Extract clean, sorted display names for genre_ or cat_ columns."""
    opts: list[str] = []
    for col in feature_cols:
        if col.lower().startswith(prefix):
            raw = col[len(prefix) :].replace("_", " ").strip()
            opts.append(raw)
    return sorted(set(opts), key=str.lower)


def prompt_multi_select(label: str, options: list[str], default: list[str]) -> set[str]:
    """Let users enter case-insensitive names, numbers, or '?' to browse options."""
    default_str = ", ".join(default)
    opt_lower_map = {opt.lower(): opt for opt in options}

    while True:
        raw = input(
            f"{label} (comma-separated names/numbers, or '?' to browse) [{default_str}]: "
        ).strip()

        if not raw:
            return {d.lower() for d in default}

        if raw == "?":
            print(f"\nAvailable {label} ({len(options)}):")
            for i, opt in enumerate(options, start=1):
                print(f"  {i:2d}. {opt}")
            print()
            continue

        selected: set[str] = set()
        unmatched: list[str] = []

        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            if tok.isdigit():
                idx = int(tok)
                if 1 <= idx <= len(options):
                    selected.add(options[idx - 1].lower())
                else:
                    unmatched.append(tok)
            elif tok.lower() in opt_lower_map:
                selected.add(tok.lower())
            else:
                unmatched.append(tok)

        if unmatched:
            print(
                f"  Unrecognized: {', '.join(unmatched)}. "
                "Type '?' to browse valid options, or press Enter to accept default."
            )
            continue

        return selected


def collect_game_input(feature_cols: list[str]) -> dict[str, object]:
    print("\n=== Enter Your Game's Details (Press Enter to accept defaults) ===")
    name = prompt_str("Game title", "Untitled Indie Project")
    price_usd = max(0.0, prompt_float("Price in USD (0 for Free-to-Play)", 9.99))
    release_year = prompt_int("Target/actual release year", 2026)
    language_count = max(1, prompt_int("Supported languages count", 4))
    windows = prompt_bool("Supports Windows", True)
    mac = prompt_bool("Supports macOS", False)
    linux = prompt_bool("Supports Linux", False)
    dlc_count = max(0, prompt_int("Planned/current DLC count", 0))
    achievements = max(0, prompt_int("Steam Achievements count", 15))
    steam_cloud = prompt_bool("Has Steam Cloud", True)
    trading_cards = prompt_bool("Has Steam Trading Cards", False)
    full_controller = prompt_bool("Has Full Controller Support", True)
    dualsense = prompt_bool("Has DualSense Controller Support", False)
    dualshock = prompt_bool("Has DualShock Controller Support", False)

    available_genres = get_available_options(feature_cols, "genre_")
    available_cats = get_available_options(feature_cols, "cat_")

    genres = prompt_multi_select("Genres", available_genres, ["Indie", "Action"])
    categories = prompt_multi_select(
        "Categories",
        available_cats,
        ["Single-player", "Steam Achievements", "Steam Cloud"],
    )

    platform_count = int(windows) + int(mac) + int(linux)
    is_free = 1.0 if price_usd == 0.0 else 0.0
    log_price = float(np.log1p(price_usd))

    return {
        "name": name,
        "price_usd": price_usd,
        "is_free": is_free,
        "log_price": log_price,
        "release_year": float(release_year),
        "language_count": float(language_count),
        "platform_count": float(max(1, platform_count)),
        "windows": float(int(windows)),
        "mac": float(int(mac)),
        "linux": float(int(linux)),
        "DLC count": float(dlc_count),
        "Achievements": float(achievements),
        "steam_cloud": steam_cloud,
        "trading_cards": trading_cards,
        "full_controller": full_controller,
        "dualsense": dualsense,
        "dualshock": dualshock,
        "genres": genres,
        "categories": categories,
    }


def build_aligned_features(
    game: dict[str, object],
    feature_cols: list[str],
    model_df: pd.DataFrame | None,
    X_train: pd.DataFrame | None,
) -> pd.DataFrame:
    """Construct a 1-row DataFrame matching feature_cols and standardized training scale."""
    row = pd.Series(0.0, index=feature_cols, dtype=float)

    direct_values: dict[str, float] = {
        "is_free": float(game["is_free"]),
        "log_price": float(game["log_price"]),
        "Price": float(game["price_usd"]),
        "release_year": float(game["release_year"]),
        "language_count": float(game["language_count"]),
        "platform_count": float(game["platform_count"]),
        "Windows": float(game["windows"]),
        "Mac": float(game["mac"]),
        "Linux": float(game["linux"]),
        "DLC count": float(game["DLC count"]),
        "Achievements": float(game["Achievements"]),
    }

    genres: set[str] = game["genres"]  # type: ignore[assignment]
    categories: set[str] = game["categories"]  # type: ignore[assignment]
    if bool(game["steam_cloud"]):
        categories.add("steam cloud")
    if bool(game["trading_cards"]):
        categories.add("steam trading cards")
    if bool(game["full_controller"]):
        categories.add("full controller support")
    if bool(game["dualsense"]):
        categories.add("dualsense controller support")
    if bool(game["dualshock"]):
        categories.add("dualshock controller support")

    for col in feature_cols:
        col_l = col.lower()
        if col in direct_values:
            row[col] = direct_values[col]
        elif col_l.startswith("genre_"):
            tok = col_l.removeprefix("genre_").replace("_", " ").strip()
            if tok in genres:
                row[col] = 1.0
        elif col_l.startswith("cat_"):
            tok = col_l.removeprefix("cat_").replace("_", " ").strip()
            if tok in categories:
                row[col] = 1.0

    for col in feature_cols:
        is_binary_val = row[col] in (0.0, 1.0) and (
            col.startswith(("genre_", "cat_"))
            or col in {"is_free", "Windows", "Mac", "Linux"}
        )
        if is_binary_val:
            continue

        if X_train is not None and col in X_train.columns:
            if model_df is not None and col in model_df.columns:
                series = pd.to_numeric(model_df[col], errors="coerce").dropna()
                if len(series) > 1 and series.std() > 1e-9:
                    row[col] = (float(row[col]) - float(series.mean())) / float(series.std())

    return pd.DataFrame([row], columns=feature_cols)


def assign_closest_cluster(
    game: dict[str, object],
    profiles_df: pd.DataFrame,
) -> tuple[int, dict[str, float]]:
    """Assign closest k=5 cluster using standardized comparable profile metrics."""
    compare_cols = [
        c
        for c in [
            "is_free",
            "log_price",
            "release_year",
            "DLC count",
            "Achievements",
            "language_count",
            "platform_count",
        ]
        if c in profiles_df.columns
    ]

    game_vec = np.array(
        [
            float(game["is_free"])
            if c == "is_free"
            else float(game["log_price"])
            if c == "log_price"
            else float(game["release_year"])
            if c == "release_year"
            else float(game["DLC count"])
            if c == "DLC count"
            else float(game["Achievements"])
            if c == "Achievements"
            else float(game["language_count"])
            if c == "language_count"
            else float(game["platform_count"])
            for c in compare_cols
        ],
        dtype=float,
    )

    mat = profiles_df[compare_cols].to_numpy(dtype=float)
    col_means = np.nanmean(mat, axis=0)
    col_stds = np.nanstd(mat, axis=0)
    col_stds = np.where(col_stds < 1e-9, 1.0, col_stds)

    z_mat = (mat - col_means) / col_stds
    z_game = (game_vec - col_means) / col_stds

    dists = np.linalg.norm(z_mat - z_game, axis=1)
    best_pos = int(np.argmin(dists))
    best_cluster = int(profiles_df.index[best_pos])
    info = {c: float(profiles_df.iloc[best_pos][c]) for c in profiles_df.columns}
    return best_cluster, info


def format_player_estimate(cluster_info: dict[str, float], prob_100k: float) -> str:
    """Format an intuitive player estimate anchored to the matched segment's owners_min."""
    base_owners = int(round(cluster_info.get("owners_min", 0.0)))
    factor = 0.5 + prob_100k
    est_players = max(500, int(round(base_owners * factor)))
    ccu_note = ""
    if "Peak CCU" in cluster_info and not np.isnan(cluster_info["Peak CCU"]):
        ccu_note = f" (avg peak concurrent ~{int(round(cluster_info['Peak CCU'])):,} in segment)"
    return f"~{est_players:,} estimated owners (segment baseline ~{base_owners:,}){ccu_note}"


def generate_improvements(
    game: dict[str, object],
    prob_100k: float,
    cluster_id: int,
    rules_df: pd.DataFrame,
) -> list[str]:
    improvements: list[str] = []

    if not bool(game["full_controller"]):
        improvements.append(
            "add controller support (especially for action/adventure gameplay and controller-friendly UX)"
        )
    elif not (bool(game["dualsense"]) or bool(game["dualshock"])):
        improvements.append(
            "add DualSense/DualShock button prompt and controller support alongside existing controller support"
        )

    has_cloud = bool(game["steam_cloud"])
    has_cards = bool(game["trading_cards"])
    if not (has_cloud and has_cards):
        missing = [
            name
            for name, flag in [("Steam Cloud", has_cloud), ("Steam Trading Cards", has_cards)]
            if not flag
        ]
        lift_txt = ""
        if not rules_df.empty and "lift" in rules_df.columns:
            lift_txt = f" (lift {float(rules_df.iloc[0]['lift']):.2f} on >=100k ownership rule)"
        improvements.append(f"enable {' and '.join(missing)}{lift_txt}")

    if float(game["platform_count"]) < 2:
        improvements.append("consider adding macOS or Linux support to expand beyond Windows-only reach")

    if float(game["language_count"]) < 6:
        improvements.append("expand localization beyond a small language set to reach wider international audiences")

    if cluster_id == 1 and float(game["DLC count"]) == 0:
        improvements.append("plan post-launch updates or DLC to avoid getting lost in newer/long-tail catalog volume")
    elif cluster_id == 4:
        improvements.append("focus on genuine player engagement and active playability rather than high language/achievement counts alone")

    if float(game["release_year"]) >= 2024:
        improvements.append(
            "account for newer-release baseline rates (0.04% in recent test data): build wishlists, a demo, and post-launch momentum rather than relying on metadata alone"
        )
    elif prob_100k < 0.85:
        improvements.append(
            "invest early in store page conversion (capsule art, trailer, demo) and wishlist momentum ahead of launch"
        )

    return improvements


def main() -> None:
    missing_paths: list[Path] = []
    for p in [LOGREG_PATH, FEATURE_COLS_PATH, CLUSTER_PROFILES_PATH]:
        if not p.exists():
            missing_paths.append(p)
    rules_path = HIGH_OWN_RULES_PATH if HIGH_OWN_RULES_PATH.exists() else ASSOC_RULES_PATH
    if not rules_path.exists():
        missing_paths.append(HIGH_OWN_RULES_PATH)

    if missing_paths:
        formatted = "\n".join(f"  - {p}" for p in missing_paths)
        raise FileNotFoundError(
            "Missing required pipeline artifacts for all three pillars (model, k=5 clustering, and rules):\n"
            f"{formatted}\n"
            "Run train_models.py, cluster_games.py, and mine_rules.py (or launch via main.py) first."
        )

    clf = joblib.load(LOGREG_PATH)
    feature_cols: list[str] = joblib.load(FEATURE_COLS_PATH)
    profiles_df = pd.read_csv(CLUSTER_PROFILES_PATH, index_col=0)
    rules_df = pd.read_csv(rules_path)

    model_df = pd.read_csv(MODEL_CSV_PATH, low_memory=False) if MODEL_CSV_PATH.exists() else None
    x_train_path = SPLIT_DIR / "X_train.csv"
    X_train = pd.read_csv(x_train_path, low_memory=False) if x_train_path.exists() else None

    game = collect_game_input(feature_cols)
    X_game = build_aligned_features(game, feature_cols, model_df, X_train)

    if hasattr(clf, "predict_proba"):
        prob_100k = float(clf.predict_proba(X_game)[0, 1])
    else:
        logit = float(clf.decision_function(X_game)[0])
        prob_100k = 1.0 / (1.0 + np.exp(-logit))

    cluster_id, cluster_info = assign_closest_cluster(game, profiles_df)
    seg_hit_pct = cluster_info.get("high_ownership", 0.0) * 100
    player_est_str = format_player_estimate(cluster_info, prob_100k)
    improvements = generate_improvements(game, prob_100k, cluster_id, rules_df)

    print(f"\n=== Summary for '{game['name']}' ===")
    print(f"estimated player count     : {player_est_str}")
    print(
        f"metadata alignment score   : {prob_100k * 100:.1f}% "
        "(relative Logistic Regression ranking score, NOT a guaranteed probability of >=100k owners)"
    )
    print(
        f"segment historical hit rate: {seg_hit_pct:.1f}% of past Cluster {cluster_id} titles "
        "reached >=100k owners (historical benchmark, not a guarantee)"
    )

    print("\n=== Tailored Recommendations ===")
    for rec in improvements:
        print(f"recommendation for improvement : {rec}")

    try:
        input("\nPress Enter to close this window...")
    except EOFError:
        pass


if __name__ == "__main__":
    main()
