from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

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

OUT_BASE = DATASETS_DIR / "rules_outputs"
CSV_DIR = OUT_BASE / "csv"
ARTIFACTS_DIR = OUT_BASE / "artifacts"
REPORT_PATH = ARTIFACTS_DIR / "rules_report.txt"

MIN_SUPPORT = 0.015
MIN_CONFIDENCE = 0.35
MIN_LIFT = 1.25
MAX_ITEMSET_LEN = 3
TOP_RULES_TO_PRINT = 25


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


def build_transaction_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build a boolean item matrix from Genres, Categories, and catalog flags."""
    cols: dict[str, pd.Series] = {}

    if "is_free" in df.columns:
        free_num = pd.to_numeric(df["is_free"], errors="coerce").fillna(0)
        cols["trait:free_to_play"] = free_num > 0.5
        cols["trait:paid_game"] = free_num <= 0.5

    if "platform_count" in df.columns:
        plat_num = pd.to_numeric(df["platform_count"], errors="coerce").fillna(1)
        cols["trait:multi_platform"] = plat_num >= 2

    if "high_ownership" in df.columns:
        own_num = pd.to_numeric(df["high_ownership"], errors="coerce").fillna(0)
        cols["outcome:high_ownership_100k"] = own_num > 0.5

    for raw_col, prefix in [("Genres", "genre"), ("Categories", "cat")]:
        if raw_col not in df.columns:
            continue
        parsed = df[raw_col].apply(parse_tokens)
        counts: dict[str, int] = {}
        for toks in parsed:
            for t in toks:
                counts[t] = counts.get(t, 0) + 1

        min_cnt = max(1, int(np.ceil(MIN_SUPPORT * len(df))))
        kept_tokens = sorted([t for t, c in counts.items() if c >= min_cnt])
        for tok in kept_tokens:
            cols[f"{prefix}:{tok}"] = parsed.apply(lambda toks, target=tok: target in toks)

    if not cols:
        raise ValueError("No suitable columns found to construct association rule items.")

    return pd.DataFrame(cols, index=df.index).astype(bool)


def mine_with_fallback(
    tx_df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Use mlxtend fpgrowth if installed; otherwise compute frequent itemsets/rules directly."""
    try:
        from mlxtend.frequent_patterns import association_rules, fpgrowth

        freq_df = fpgrowth(tx_df, min_support=min_support, use_colnames=True, max_len=max_len)
        if freq_df.empty:
            return pd.DataFrame(), pd.DataFrame(), "mlxtend.fpgrowth (empty)"

        rules_df = association_rules(freq_df, metric="lift", min_threshold=min_lift)
        if not rules_df.empty:
            rules_df = rules_df[rules_df["confidence"] >= min_confidence].copy()
            rules_df["antecedents_str"] = rules_df["antecedents"].apply(
                lambda s: ", ".join(sorted(s))
            )
            rules_df["consequents_str"] = rules_df["consequents"].apply(
                lambda s: ", ".join(sorted(s))
            )
            rules_df = rules_df.sort_values(
                by=["lift", "confidence", "support"], ascending=[False, False, False]
            ).reset_index(drop=True)

        freq_out = freq_df.copy()
        freq_out["items_str"] = freq_out["itemsets"].apply(lambda s: ", ".join(sorted(s)))
        freq_out["length"] = freq_out["itemsets"].apply(len)
        freq_out = freq_out[["items_str", "length", "support"]].sort_values(
            by=["support", "length"], ascending=[False, True]
        ).reset_index(drop=True)
        return freq_out, rules_df, "mlxtend.fpgrowth"
    except ImportError:
        n_rows = len(tx_df)
        min_cnt = max(1, int(np.ceil(min_support * n_rows)))
        col_sums = tx_df.sum(axis=0)
        freq_items = [c for c, cnt in col_sums.items() if cnt >= min_cnt]

        support_map: dict[tuple[str, ...], float] = {}
        itemset_records: list[dict[str, object]] = []

        mat = tx_df[freq_items].to_numpy(dtype=np.uint8)
        col_to_idx = {c: i for i, c in enumerate(freq_items)}

        for k in range(1, max_len + 1):
            for comb in combinations(freq_items, k):
                idxs = [col_to_idx[c] for c in comb]
                cnt = int((mat[:, idxs].sum(axis=1) == k).sum())
                if cnt >= min_cnt:
                    sup = cnt / n_rows
                    support_map[comb] = sup
                    itemset_records.append(
                        {
                            "items_str": ", ".join(comb),
                            "length": k,
                            "support": round(sup, 6),
                        }
                    )

        rule_records: list[dict[str, object]] = []
        for itemset, sup_ab in support_map.items():
            if len(itemset) < 2:
                continue
            for r in range(1, len(itemset)):
                for ant in combinations(itemset, r):
                    cons = tuple(x for x in itemset if x not in ant)
                    sup_a = support_map.get(ant)
                    sup_c = support_map.get(cons)
                    if not sup_a or not sup_c:
                        continue
                    conf = sup_ab / sup_a
                    lift = conf / sup_c
                    if conf >= min_confidence and lift >= min_lift:
                        rule_records.append(
                            {
                                "antecedents_str": ", ".join(ant),
                                "consequents_str": ", ".join(cons),
                                "support": round(sup_ab, 6),
                                "confidence": round(conf, 6),
                                "lift": round(lift, 6),
                            }
                        )

        freq_out = pd.DataFrame(itemset_records).sort_values(
            by=["support", "length"], ascending=[False, True]
        ).reset_index(drop=True)
        rules_out = pd.DataFrame(rule_records)
        if not rules_out.empty:
            rules_out = rules_out.sort_values(
                by=["lift", "confidence", "support"], ascending=[False, False, False]
            ).reset_index(drop=True)
        return freq_out, rules_out, "python_fallback (install mlxtend for faster FP-Growth)"


def main() -> None:
    source_path = MODEL_CSV_PATH if MODEL_CSV_PATH.exists() else EDA_CSV_PATH
    if not source_path.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_CSV_PATH} or {EDA_CSV_PATH}. Run clean_dataset.py first."
        )

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(source_path, low_memory=False)
    tx_df = build_transaction_matrix(df)
    freq_df, rules_df, engine_used = mine_with_fallback(
        tx_df=tx_df,
        min_support=MIN_SUPPORT,
        min_confidence=MIN_CONFIDENCE,
        min_lift=MIN_LIFT,
        max_len=MAX_ITEMSET_LEN,
    )

    freq_df.to_csv(CSV_DIR / "frequent_itemsets.csv", index=False)

    export_cols = [
        c
        for c in ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
        if not rules_df.empty and c in rules_df.columns
    ]
    rules_export = rules_df[export_cols].copy() if not rules_df.empty else pd.DataFrame(columns=export_cols)
    rules_export.to_csv(CSV_DIR / "association_rules.csv", index=False)

    if not rules_export.empty:
        own_rules = rules_export[
            rules_export["consequents_str"].str.contains("high_ownership_100k", na=False)
        ].copy()
    else:
        own_rules = pd.DataFrame(columns=export_cols)
    own_rules.to_csv(CSV_DIR / "high_ownership_rules.csv", index=False)

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        with redirect_stdout(report_file):
            print(f"Source dataset: {source_path} ({len(df):,} rows)")
            print(f"Transaction matrix: {tx_df.shape[0]:,} rows x {tx_df.shape[1]} boolean items")
            print(f"Mining engine: {engine_used}")
            print(
                f"Thresholds: min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, "
                f"min_lift={MIN_LIFT}, max_len={MAX_ITEMSET_LEN}\n"
            )
            print(f"Frequent itemsets found: {len(freq_df):,}")
            print(f"Filtered association rules found: {len(rules_export):,}")
            print(f"High-ownership consequent rules found: {len(own_rules):,}\n")

            if not rules_export.empty:
                print(f"--- Top {min(TOP_RULES_TO_PRINT, len(rules_export))} Rules by Lift ---")
                print(rules_export.head(TOP_RULES_TO_PRINT).to_string(index=False))

            if not own_rules.empty:
                print("\n--- High-Ownership (>=100k) Consequent Rules ---")
                print(own_rules.head(TOP_RULES_TO_PRINT).to_string(index=False))

            print(f"\nSaved CSVs to:      {CSV_DIR.resolve()}")
            print(f"Saved artifacts to: {ARTIFACTS_DIR.resolve()}")

    print(f"Mined {len(freq_df):,} frequent itemsets and {len(rules_export):,} rules using {engine_used}.")
    print(f"Saved report to: {REPORT_PATH.resolve()}")


if __name__ == "__main__":
    main()
