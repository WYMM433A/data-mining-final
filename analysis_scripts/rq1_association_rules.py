"""
RQ1: Which technical skills are frequently requested together?
Association rule mining with FP-Growth (mlxtend).

Usage (from project root):
    python analysis_scripts/rq1_association_rules.py
    python analysis_scripts/rq1_association_rules.py --matrix outputs/09_job_skill_matrix/job_skill_matrix_listing_level.csv --out-dir outputs/11_association_rules_listing

The default run writes the description-level rules the dashboard reads.
"""

import argparse
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

DEFAULT_MATRIX = Path("outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv")
DEFAULT_OUT = Path("outputs/11_association_rules")

MIN_SUPPORT_OVERALL = 0.02
MIN_SUPPORT_FAMILY = 0.05
MAX_LEN = 4
MIN_CONFIDENCE = 0.40
MIN_LIFT = 1.20
META_COLS = ["job_id", "description_group_id", "job_family"]


def mine_rules(basket_df: pd.DataFrame, min_support: float, label: str):
    print(f"\n=== Mining {label} (min_support={min_support}) ===")
    if len(basket_df) < 20:
        print("  Too few rows, skipping.")
        return None, None

    freq = fpgrowth(
        basket_df,
        min_support=min_support,
        use_colnames=True,
        max_len=MAX_LEN,
        verbose=0,
    )
    print(f"  Frequent itemsets: {len(freq)}")
    if len(freq) == 0:
        return freq, None

    rules = association_rules(freq, metric="confidence", min_threshold=MIN_CONFIDENCE)
    rules = rules[rules["lift"] >= MIN_LIFT].copy()
    rules["rule_size"] = rules["antecedents"].apply(len) + rules["consequents"].apply(len)
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules["rule"] = rules["antecedents_str"] + " → " + rules["consequents_str"]
    print(f"  Rules after confidence/lift filter: {len(rules)}")
    return freq, rules


def run(matrix_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {matrix_path}...")
    df = pd.read_csv(matrix_path)
    skill_cols = [column for column in df.columns if column not in META_COLS]
    skill_matrix = df[skill_cols].astype(bool)
    print(f"Matrix shape: {skill_matrix.shape}")
    print(f"Average skills per posting: {skill_matrix.sum(axis=1).mean():.1f}")

    freq_overall, rules_overall = mine_rules(skill_matrix, MIN_SUPPORT_OVERALL, "overall")
    if freq_overall is not None:
        freq_overall.to_csv(out_dir / "frequent_itemsets_overall.csv", index=False)
    if rules_overall is not None:
        rules_overall.to_csv(out_dir / "rules_overall.csv", index=False)

    all_family_rules = []
    for fam in sorted(df["job_family"].dropna().unique()):
        freq_f, rules_f = mine_rules(
            skill_matrix.loc[df["job_family"] == fam],
            MIN_SUPPORT_FAMILY,
            f"family={fam}",
        )
        if rules_f is not None and len(rules_f) > 0:
            rules_f = rules_f.copy()
            rules_f["job_family"] = fam
            all_family_rules.append(rules_f)
            rules_f.to_csv(out_dir / f"rules_{fam}.csv", index=False)

    if all_family_rules:
        pd.concat(all_family_rules, ignore_index=True).to_csv(
            out_dir / "rules_all_families.csv", index=False
        )

    print(f"\nDone. Results in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine skill association rules.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.matrix, args.out_dir)


if __name__ == "__main__":
    main()
