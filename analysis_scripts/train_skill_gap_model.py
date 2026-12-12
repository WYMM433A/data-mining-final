"""Train and evaluate the masked-skill recommender.

Run from the repository root with the data-mining Conda environment:
    python analysis_scripts/train_skill_gap_model.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "outputs" / "09_job_skill_matrix" / "job_skill_matrix_description_level.csv"
OUTPUT_DIR = ROOT / "outputs" / "13_skill_gap"
MODEL_PATH = OUTPUT_DIR / "skill_gap_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics_by_seed.csv"
SUMMARY_PATH = OUTPUT_DIR / "run_summary.json"
META_COLS = ["job_id", "description_group_id", "job_family"]
TRAIN_SEED = 42
TRAIN_MASK_SEEDS = (101, 102, 103)
TEST_MASK_SEEDS = (201, 202, 203)
TEST_SIZE = 0.20
MASK_FRACTION = 0.30
MIN_TRAIN_POSTINGS = 30
TOP_K = 10
MIN_SUPPORT_OVERALL = 0.02
MIN_SUPPORT_FAMILY = 0.05
MIN_CONFIDENCE = 0.40
MIN_LIFT = 1.20
MAX_ITEMSET_LENGTH = 4


def _validate_matrix(df: pd.DataFrame) -> list[str]:
    missing = set(META_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Matrix is missing required columns: {sorted(missing)}")
    skills = [column for column in df.columns if column not in META_COLS]
    if not skills:
        raise ValueError("Matrix has no skill columns.")
    if df["description_group_id"].isna().any() or df["description_group_id"].duplicated().any():
        raise ValueError("Description-level matrix must have one row per non-null group ID.")
    if df["job_family"].isna().any():
        raise ValueError("Matrix contains postings without a job family.")
    values = df[skills].to_numpy()
    if not np.isin(values, [0, 1]).all():
        raise ValueError("Skill columns must contain only 0/1 values.")
    return skills


def _make_masked_row(
    row: np.ndarray,
    family_index: int,
    family_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    present = np.flatnonzero(row)
    hidden_count = min(
        len(present) - 1,
        max(1, round(MASK_FRACTION * len(present))),
    )
    hidden = rng.choice(present, size=hidden_count, replace=False)
    visible = row.copy()
    visible[hidden] = 0
    family_features = np.zeros(family_count, dtype=np.uint8)
    family_features[family_index] = 1
    return np.concatenate((visible, family_features)), hidden


def _build_rules(train_df: pd.DataFrame, skill_cols: list[str]) -> dict[str, list[dict]]:
    rules_by_family: dict[str, list[dict]] = {}
    family_values = train_df["job_family"].to_numpy()
    skills = train_df[skill_cols].astype(bool)
    for family in sorted(train_df["job_family"].unique()):
        subset = skills.loc[family_values == family]
        if len(subset) < 20:
            rules_by_family[family] = []
            continue
        frequent = fpgrowth(
            subset,
            min_support=MIN_SUPPORT_FAMILY,
            use_colnames=True,
            max_len=MAX_ITEMSET_LENGTH,
        )
        if frequent.empty:
            rules_by_family[family] = []
            continue
        mined = association_rules(
            frequent,
            metric="confidence",
            min_threshold=MIN_CONFIDENCE,
        )
        mined = mined.loc[mined["lift"] >= MIN_LIFT]
        rules_by_family[family] = [
            {
                "antecedents": frozenset(row.antecedents),
                "consequents": frozenset(row.consequents),
                "confidence": float(row.confidence),
                "lift": float(row.lift),
                "support": float(row.support),
            }
            for row in mined.itertuples(index=False)
        ]
    return rules_by_family


def _recommend_rules(
    visible: set[int],
    family: str,
    rules_by_family: dict[str, list[dict]],
    skill_cols: list[str],
    skill_index: dict[str, int],
    eligible: np.ndarray,
) -> list[int]:
    best: dict[int, tuple[float, float, float]] = {}
    for rule in rules_by_family.get(family, []):
        antecedents = {skill_index[name] for name in rule["antecedents"]}
        if not antecedents.issubset(visible):
            continue
        score = (rule["confidence"], rule["lift"], rule["support"])
        for name in rule["consequents"]:
            index = skill_index[name]
            if eligible[index] and index not in visible and score > best.get(index, (-1, -1, -1)):
                best[index] = score
    ranked = sorted(best, key=lambda index: (best[index], skill_cols[index]), reverse=True)
    return ranked[:TOP_K]


def _top_indices(scores: np.ndarray, visible: set[int], eligible: np.ndarray) -> list[int]:
    candidates = [
        (int(skill_index), float(scores[score_index]))
        for score_index, skill_index in enumerate(np.flatnonzero(eligible))
        if int(skill_index) not in visible
    ]
    return [
        skill_index
        for skill_index, _ in sorted(
            candidates,
            key=lambda item: (-item[1], item[0]),
        )[:TOP_K]
    ]


def _metric_row(
    method: str,
    seed: int | str,
    family: str,
    postings: int,
    hidden_total: int,
    hidden_eligible: int,
    hits: int,
    returned: int,
) -> dict:
    return {
        "method": method,
        "seed": seed,
        "family": family,
        "test_postings": postings,
        "hidden_skill_instances": hidden_total,
        "hidden_eligible_instances": hidden_eligible,
        "eligible_coverage": hidden_eligible / hidden_total if hidden_total else 0.0,
        "recall_at_10": hits / hidden_total if hidden_total else 0.0,
        "precision_at_10": hits / (TOP_K * postings) if postings else 0.0,
        "average_suggestions": returned / postings if postings else 0.0,
    }


def main() -> None:
    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MATRIX_PATH)
    skill_cols = _validate_matrix(df)
    families = sorted(df["job_family"].unique())
    family_to_index = {family: index for index, family in enumerate(families)}
    skills = df[skill_cols].to_numpy(dtype=np.uint8)
    n_skills = len(skill_cols)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        random_state=TRAIN_SEED,
        stratify=df["job_family"],
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    train_skills = skills[train_idx]
    test_skills = skills[test_idx]

    eligible = train_skills.sum(axis=0) >= MIN_TRAIN_POSTINGS
    if not eligible.any():
        raise ValueError("No skills meet the minimum training-posting threshold.")
    train_families = train_df["job_family"].to_numpy()
    train_family_features = np.eye(len(families), dtype=np.uint8)[
        np.array([family_to_index[value] for value in train_families])
    ]

    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    for seed in TRAIN_MASK_SEEDS:
        rng = np.random.default_rng(seed)
        for row, family_features in zip(train_skills, train_family_features):
            if int(row.sum()) < 2:
                continue
            family_index = int(np.argmax(family_features))
            features, hidden = _make_masked_row(row, family_index, len(families), rng)
            target = np.zeros(n_skills, dtype=np.uint8)
            target[hidden] = 1
            x_rows.append(features)
            y_rows.append(target[eligible])

    x_train = csr_matrix(np.asarray(x_rows, dtype=np.uint8))
    y_train = np.asarray(y_rows, dtype=np.uint8)
    model = OneVsRestClassifier(
        LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(x_train, y_train)

    train_family_counts = train_df.groupby("job_family")[skill_cols].sum().astype(int)
    train_family_sizes = train_df.groupby("job_family").size().astype(int)
    rules_by_family = _build_rules(train_df, skill_cols)

    skill_index = {skill: index for index, skill in enumerate(skill_cols)}
    metric_rows: list[dict] = []
    eligible_indices = np.flatnonzero(eligible)

    for seed in TEST_MASK_SEEDS:
        rng = np.random.default_rng(seed)
        buckets: dict[tuple[str, str], list[int]] = {}
        predictions: list[np.ndarray] = []
        test_records = []
        for row, family in zip(test_skills, test_df["job_family"].to_numpy()):
            if int(row.sum()) < 2:
                continue
            visible_features, hidden = _make_masked_row(
                row, family_to_index[family], len(families), rng
            )
            visible = set(np.flatnonzero(visible_features[:n_skills]).tolist())
            test_records.append((family, hidden, visible))
            predictions.append(visible_features)

        x_test = csr_matrix(np.asarray(predictions, dtype=np.uint8))
        probabilities = model.predict_proba(x_test)
        for (family, hidden, visible), scores in zip(test_records, probabilities):
            truth = set(int(index) for index in hidden)
            truth_eligible = truth.intersection(eligible_indices)
            recommendations = {
                "model": _top_indices(scores, visible, eligible),
                "family_frequency": [
                    index
                    for index in sorted(
                        (i for i in eligible_indices if i not in visible),
                        key=lambda i: (-int(train_family_counts.loc[family, skill_cols[i]]), int(i)),
                    )[:TOP_K]
                ],
                "association_rules": _recommend_rules(
                    visible, family, rules_by_family, skill_cols, skill_index, eligible
                ),
            }
            for method, ranked in recommendations.items():
                key = (method, family)
                bucket = buckets.setdefault(key, [0, 0, 0, 0, 0])
                bucket[0] += 1
                bucket[1] += len(truth)
                bucket[2] += len(truth_eligible)
                bucket[3] += len(truth.intersection(ranked))
                bucket[4] += len(ranked)

        for method in ("model", "family_frequency", "association_rules"):
            for family in families:
                values = buckets.get((method, family), [0, 0, 0, 0, 0])
                metric_rows.append(
                    _metric_row(
                        method,
                        seed,
                        family,
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                        values[4],
                    )
                )
            totals = np.sum(
                [buckets.get((method, family), [0, 0, 0, 0, 0]) for family in families],
                axis=0,
            )
            metric_rows.append(
                _metric_row(
                    method,
                    seed,
                    "overall",
                    *[int(value) for value in totals],
                )
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(METRICS_PATH, index=False)
    artifact = {
        "model": model,
        "skill_columns": skill_cols,
        "family_to_index": family_to_index,
        "eligible_mask": eligible,
        "train_family_counts": train_family_counts,
        "train_family_sizes": train_family_sizes,
        "train_seed": TRAIN_SEED,
        "train_mask_seeds": TRAIN_MASK_SEEDS,
        "mask_fraction": MASK_FRACTION,
        "min_train_postings": MIN_TRAIN_POSTINGS,
    }
    joblib.dump(artifact, MODEL_PATH)

    matrix_hash = hashlib.sha256(MATRIX_PATH.read_bytes()).hexdigest()
    overall = metrics.loc[metrics["family"] == "overall"]
    summary = {
        "matrix": str(MATRIX_PATH.relative_to(ROOT)),
        "matrix_sha256": matrix_hash,
        "matrix_rows": int(len(df)),
        "skill_count": n_skills,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "eligible_skill_count": int(eligible.sum()),
        "families": families,
        "train_seed": TRAIN_SEED,
        "train_mask_seeds": TRAIN_MASK_SEEDS,
        "test_mask_seeds": TEST_MASK_SEEDS,
        "mask_fraction": MASK_FRACTION,
        "min_train_postings": MIN_TRAIN_POSTINGS,
        "model": "OneVsRestClassifier(LogisticRegression(class_weight='balanced', max_iter=1000))",
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "training_seconds_including_evaluation": round(time.perf_counter() - started, 2),
        "artifacts": {
            "model": str(MODEL_PATH.relative_to(ROOT)),
            "metrics": str(METRICS_PATH.relative_to(ROOT)),
        },
        "overall_metrics_by_seed": overall[
            ["method", "seed", "recall_at_10", "precision_at_10", "eligible_coverage"]
        ].to_dict(orient="records"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
