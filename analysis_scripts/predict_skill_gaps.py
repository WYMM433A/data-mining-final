"""Score a partial skill profile with the saved skill-gap model.

Run from the repository root with the data-mining Conda environment:
    python analysis_scripts/predict_skill_gaps.py --family software --skills "React,JavaScript,Python,SQL,Git"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "13_skill_gap" / "skill_gap_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        required=True,
        help="Target family code, e.g. software, ai_ml, or cloud_devops.",
    )
    parser.add_argument(
        "--skills",
        required=True,
        help="Comma-separated matrix skill column names, e.g. React,JavaScript,Python.",
    )
    args = parser.parse_args()

    artifact = joblib.load(MODEL_PATH)
    skill_cols = artifact["skill_columns"]
    skill_index = {skill: index for index, skill in enumerate(skill_cols)}
    family_to_index = artifact["family_to_index"]
    family = args.family.strip()
    if family not in family_to_index:
        parser.error(f"Unknown family {family!r}; choose from: {', '.join(sorted(family_to_index))}")

    requested = [skill.strip() for skill in args.skills.split(",") if skill.strip()]
    if not requested:
        parser.error("Provide at least one recognized skill.")
    unknown = sorted(set(requested) - set(skill_index))
    if unknown:
        parser.error(
            "Unknown matrix skill column(s): "
            + ", ".join(unknown)
            + ". Use canonical matrix column names."
        )

    visible = {skill_index[skill] for skill in requested}
    features = np.zeros(len(skill_cols) + len(family_to_index), dtype=np.uint8)
    features[list(visible)] = 1
    features[len(skill_cols) + family_to_index[family]] = 1
    scores = artifact["model"].predict_proba(csr_matrix(features.reshape(1, -1)))[0]
    eligible_indices = np.flatnonzero(artifact["eligible_mask"])
    candidates = [
        (int(skill_index), float(scores[score_index]))
        for score_index, skill_index in enumerate(eligible_indices)
        if int(skill_index) not in visible
    ]
    ranked = sorted(candidates, key=lambda item: (-item[1], skill_cols[item[0]]))[:10]

    family_counts = artifact["train_family_counts"]
    family_size = int(artifact["train_family_sizes"].loc[family])
    print(f"Target family: {family}")
    print("Recognized skills: " + ", ".join(sorted(requested)))
    print("Top suggestions (model score is not a qualification score):")
    for rank, (index, score) in enumerate(ranked, start=1):
        skill = skill_cols[index]
        share = int(family_counts.loc[family, skill]) / family_size
        print(f"{rank:>2}. {skill.replace('_', ' '):<36} score={score:.3f}  family_share={share:.1%}")


if __name__ == "__main__":
    main()
