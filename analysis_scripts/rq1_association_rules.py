"""
RQ1: Which technical skills are frequently requested together?
Association rule mining with FP-Growth (mlxtend).

Usage (from project root):
    python analysis_scripts/rq1_association_rules.py

Outputs go to outputs/11_association_rules/
"""

import os
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules

# ---------------------------------------------------------------------------
# Config – tweak these
# ---------------------------------------------------------------------------
MATRIX_PATH = Path("outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv")
OUT_DIR = Path("outputs/11_association_rules")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_SUPPORT_OVERALL = 0.02          # 2%
MIN_SUPPORT_FAMILY = 0.05           # 5% inside a family
MAX_LEN = 4                         # max itemset size
MIN_CONFIDENCE = 0.40
MIN_LIFT = 1.20

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading matrix...")
df = pd.read_csv(MATRIX_PATH)

meta_cols = ["job_id", "description_group_id", "job_family"]
skill_cols = [c for c in df.columns if c not in meta_cols]

# Keep only postings that have at least 1 skill (safety)
skill_matrix = df[skill_cols].astype(bool)
print(f"Matrix shape: {skill_matrix.shape}")
print(f"Average skills per posting: {skill_matrix.sum(axis=1).mean():.1f}")

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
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

    rules = association_rules(
        freq,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE,
    )
    rules = rules[rules["lift"] >= MIN_LIFT].copy()
    rules["rule_size"] = rules["antecedents"].apply(len) + rules["consequents"].apply(len)
    rules = rules.sort_values(["lift", "confidence"], ascending=False)

    # Nice string columns for readability
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules["rule"] = rules["antecedents_str"] + " → " + rules["consequents_str"]

    print(f"  Rules after confidence/lift filter: {len(rules)}")
    return freq, rules

# ---------------------------------------------------------------------------
# Overall
# ---------------------------------------------------------------------------
freq_overall, rules_overall = mine_rules(skill_matrix, MIN_SUPPORT_OVERALL, "overall")

if freq_overall is not None:
    freq_overall.to_csv(OUT_DIR / "frequent_itemsets_overall.csv", index=False)
if rules_overall is not None:
    rules_overall.to_csv(OUT_DIR / "rules_overall.csv", index=False)

# ---------------------------------------------------------------------------
# Per job family
# ---------------------------------------------------------------------------
families = df["job_family"].dropna().unique()
all_family_rules = []

for fam in sorted(families):
    mask = df["job_family"] == fam
    sub = skill_matrix.loc[mask]
    freq_f, rules_f = mine_rules(sub, MIN_SUPPORT_FAMILY, f"family={fam}")
    if rules_f is not None and len(rules_f) > 0:
        rules_f = rules_f.copy()
        rules_f["job_family"] = fam
        all_family_rules.append(rules_f)
        rules_f.to_csv(OUT_DIR / f"rules_{fam}.csv", index=False)

if all_family_rules:
    pd.concat(all_family_rules, ignore_index=True).to_csv(
        OUT_DIR / "rules_all_families.csv", index=False
    )

print(f"\nDone. Results in {OUT_DIR}")
print("Main files:")
print("  - frequent_itemsets_overall.csv")
print("  - rules_overall.csv")
print("  - rules_all_families.csv")
print("  - rules_<family>.csv")
