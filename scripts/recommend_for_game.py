"""Step 8: console advisor. Enter a game's PRE-RELEASE details, get a model score, its rank among real games, the
matching segment, matching association rules and data-driven suggestions (each backed by a model re-score)."""
from advisor_core import *


def ask(label: str, default, cast=str):
    try:
        raw = input(f"{label} [{default}]: ").strip()
    except EOFError:
        return default
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        print(f"  invalid, using {default}")
        return default


def yn(label: str, default: int) -> int:
    try:
        raw = input(f"{label} (y/n) [{'y' if default else 'n'}]: ").strip().lower()
    except EOFError:
        return default
    return default if not raw else int(raw in {"y", "yes", "1", "true"})


def pick(label: str, options: list[str], default: list[str]) -> list[str]:
    try:
        raw = input(f"{label} (comma-separated names, '?' to list) [{', '.join(default)}]: ").strip()
    except EOFError:
        return default
    while raw == "?":
        print("  " + ", ".join(options)); raw = input(f"{label}: ").strip()
    if not raw:
        return default
    lower = {o.lower(): o for o in options}
    chosen = [lower[t.strip().lower()] for t in raw.split(",") if t.strip().lower() in lower]
    return chosen or default


def main() -> None:
    A = load_artifacts()
    d = DEFAULT_GAME
    print("\n=== Enter your game's PRE-RELEASE details (Enter = default) ===")
    g = dict(price=max(0.0, ask("Price in USD (0 = free)", d["price"], float)), month=min(12, max(1, ask("Release month (1-12)", d["month"], int))),
             required_age=ask("Required age", d["required_age"], int), windows=yn("Windows", 1), mac=yn("macOS", 0), linux=yn("Linux", 0),
             language_count=max(1, ask("Supported languages", d["language_count"], int)), audio_count=max(0, ask("Full-audio languages", d["audio_count"], int)),
             screenshots=max(0, ask("Screenshots", d["screenshots"], int)), movies=max(0, ask("Trailers/movies", d["movies"], int)),
             desc_words=max(0, ask("Store description length (words)", d["desc_words"], int)), has_website=yn("Has website", 1),
             has_support_url=yn("Has support URL", 1), has_support_email=yn("Has support email", 1),
             genres=pick("Genres", A["prep"]["genre_tokens"], [x for x in d["genres"] if x in A["prep"]["genre_tokens"]] or A["prep"]["genre_tokens"][:1]),
             categories=pick("Categories", A["prep"]["cat_tokens"], [x for x in d["categories"] if x in A["prep"]["cat_tokens"]] or A["prep"]["cat_tokens"][:1]),
             dev_games=max(0, ask("Developer's previous games", 0, int)), dev_hits=0, self_published=yn("Self-published", 1), pub_games=0, pub_hits=0)
    if g["dev_games"]:
        g["dev_hits"] = min(g["dev_games"], max(0, ask("  ...of which hits (100k+ owners)", 0, int)))
    if not g["self_published"]:
        g["pub_games"] = max(0, ask("Publisher's previous games", 0, int))
        if g["pub_games"]:
            g["pub_hits"] = min(g["pub_games"], max(0, ask("  ...of which hits", 0, int)))
    r = full_report(g, A); seg = r["segment_row"]
    print("\n=== Result ===")
    print(f"Model hit score : {r['score'] * 100:.1f}%  -> ranks above {r['percentile']:.0f}% of the newest real games")
    print("  (a ranking score from a class-balanced model, NOT a guaranteed probability of 100k+ owners)")
    print(f"Segment         : cluster {r['segment']} | {seg['share_pct']:.1f}% of games | hit rate {seg['high_ownership'] * 100:.1f}% | median price ${seg['median_price']:.2f} | typical genres: {seg['top_genres']}")
    print("\n=== Association rules that match your game (co-occurrence with 100k+ owners) ===")
    if r["rules"].empty:
        print("  none above the support/confidence/lift thresholds")
    for _, x in r["rules"].iterrows():
        print(f"  {x['antecedents_str']}  =>  HIT   (confidence {x['confidence']:.2f}, lift {x['lift']:.2f})")
    print("\n=== Suggestions (each = model re-score with ONE change; an association, not proof of cause) ===")
    if not r["advice"]:
        print("  no single change moves the score by 1+ percentile points")
    for a in r["advice"]:
        print(f"  {a['change']}: rank -> top {100 - a['new_percentile']:.0f}%  (+{a['gain_points']:.1f} percentile points)")
    try:
        input("\nPress Enter to close...")
    except EOFError:
        pass


if __name__ == "__main__":
    main()
