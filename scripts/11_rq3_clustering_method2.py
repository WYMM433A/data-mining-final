"""Explore overlapping skill-subspace clusters in the RQ3 binary matrix.

Run from the project root: python scripts\\11_rq3_clustering_method2.py
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.sparse import csr_matrix

# The pilot's filename starts with a number, so it cannot use a normal import.
pilot = importlib.import_module("11_rq3_clustering_pilot")

OUTPUT_DIR = pilot.ROOT / "outputs" / "11_rq3_clustering_subspace"
DEFAULT_MIN_SUPPORT = 0.02
DEFAULT_MIN_SKILLS = 2
DEFAULT_MAX_SKILLS = 4


def maximal_subspaces(
    binary: pd.DataFrame, min_support: float, min_skills: int, max_skills: int
) -> list[tuple[tuple[str, ...], float]]:
    """Find maximal frequent all-present cells, within the supplied size limit."""
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1].")
    if min_skills < 1 or max_skills < min_skills:
        raise ValueError("Require 1 <= min_skills <= max_skills.")
    if binary.empty or binary.columns.has_duplicates:
        raise ValueError("The skill matrix must have rows and unique skill columns.")
    if binary.isna().any().any() or not binary.isin([0, 1]).all().all():
        raise ValueError("The skill matrix must contain only binary 0/1 values.")

    frequent = fpgrowth(
        binary.astype(bool),
        min_support=min_support,
        use_colnames=True,
        max_len=max_skills,
    )
    itemsets = {
        frozenset(items): float(support)
        for items, support in zip(frequent["itemsets"], frequent["support"])
    }
    # By downward closure, every non-maximal itemset has a frequent immediate
    # superset, so marking immediate subsets avoids comparing every pair.
    nonmaximal = set()
    for items in itemsets:
        if len(items) > 1:
            nonmaximal.update(frozenset(items - {item}) for item in items)
    maximal = [
        (tuple(sorted(items)), support)
        for items, support in itemsets.items()
        if len(items) >= min_skills and items not in nonmaximal
    ]
    return sorted(maximal, key=lambda entry: (-entry[1], entry[0]))


def build_view_results(
    view: str,
    binary: pd.DataFrame,
    postings: pd.DataFrame,
    min_support: float,
    min_skills: int,
    max_skills: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Create cluster profiles, many-to-many memberships and per-posting coverage."""
    if len(binary) != len(postings):
        raise ValueError("Skill rows and posting metadata must have the same length.")
    subspaces = maximal_subspaces(binary, min_support, min_skills, max_skills)
    binary = binary.reset_index(drop=True).astype(bool)
    postings = postings.reset_index(drop=True)
    values = binary.to_numpy()
    sparse_values = csr_matrix(values.astype(np.int32))
    overall = values.mean(axis=0)
    columns = binary.columns.to_numpy()
    column_positions = {name: index for index, name in enumerate(columns)}
    families = postings["job_family_for_interpretation"].to_numpy()
    membership_count = np.zeros(len(binary), dtype=np.int64)
    profiles = []
    member_indices = []
    member_clusters = []

    for cluster, (skills, support) in enumerate(subspaces, start=1):
        positions = [column_positions[skill] for skill in skills]
        indices = np.flatnonzero(values[:, positions].all(axis=1))
        membership_count[indices] += 1
        family_names, family_sizes = np.unique(families[indices], return_counts=True)
        family_order = np.argsort(-family_sizes, kind="stable")
        skill_shares = np.asarray(sparse_values[indices].sum(axis=0)).ravel() / len(indices)
        other_skills = [
            index for index in np.argsort(-skill_shares, kind="stable")
            if index not in positions and skill_shares[index] > 0
        ][:10]
        profiles.append({
            "category_view": view,
            "cluster": cluster,
            "subspace_skills": "; ".join(skills),
            "subspace_dimensions": len(skills),
            "description_groups": len(indices),
            "support_all_groups": support,
            "largest_job_family_after_clustering": family_names[family_order[0]],
            "largest_family_share": family_sizes[family_order[0]] / len(indices),
            "family_counts_after_clustering": "; ".join(
                f"{family_names[index]}: {family_sizes[index]}" for index in family_order
            ),
            "other_common_skills": "; ".join(
                f"{columns[index]} (cluster {skill_shares[index]:.0%}; "
                f"overall {overall[index]:.0%})" for index in other_skills
            ),
            "example_postings": " | ".join(
                f"{row.description_group_id}: {row.title_for_interpretation} "
                f"[{row.job_family_for_interpretation}]"
                for row in postings.iloc[indices[:5]].itertuples(index=False)
            ),
        })
        member_indices.append(indices)
        member_clusters.append(np.full(len(indices), cluster, dtype=np.int64))

    coverage = postings.copy()
    coverage.insert(0, "category_view", view)
    coverage["skills_in_view"] = binary.sum(axis=1).to_numpy()
    coverage["cluster_memberships"] = membership_count
    coverage["matched_any_cluster"] = membership_count > 0
    assignment_columns = ["category_view", "cluster", *postings.columns]
    if member_indices:
        assignments = postings.iloc[np.concatenate(member_indices)].reset_index(drop=True)
        assignments.insert(0, "cluster", np.concatenate(member_clusters))
        assignments.insert(0, "category_view", view)
    else:
        assignments = pd.DataFrame(columns=assignment_columns)
    profile_columns = [
        "category_view", "cluster", "subspace_skills", "subspace_dimensions",
        "description_groups", "support_all_groups",
        "largest_job_family_after_clustering", "largest_family_share",
        "family_counts_after_clustering", "other_common_skills", "example_postings",
    ]
    summary = {
        "category_view": view,
        "description_groups": len(binary),
        "skill_columns": len(binary.columns),
        "min_support": min_support,
        "min_skills": min_skills,
        "max_skills": max_skills,
        "clusters": len(subspaces),
        "groups_with_no_skills_in_view": int((binary.sum(axis=1) == 0).sum()),
        "groups_in_at_least_one_cluster": int((membership_count > 0).sum()),
        "groups_in_multiple_clusters": int((membership_count > 1).sum()),
        "groups_unmatched": int((membership_count == 0).sum()),
        "total_memberships": int(membership_count.sum()),
    }
    return pd.DataFrame(profiles, columns=profile_columns), assignments, coverage, summary


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    matrix = pd.read_csv(
        pilot.MATRIX_PATH, encoding="utf-8-sig",
        dtype={"job_id": str, "description_group_id": str}, low_memory=False,
    )
    skill_columns = [
        column for column in matrix.columns
        if column not in {"job_id", "description_group_id", "job_family"}
    ]
    if matrix.description_group_id.isna().any() or matrix.description_group_id.duplicated().any():
        raise ValueError("Matrix description_group_id values must be present and unique.")
    if matrix.job_family.isna().any():
        raise ValueError("Matrix job_family values must be present for interpretation.")
    shortlist = pd.read_csv(pilot.SHORTLIST_PATH, encoding="utf-8-sig")
    views = pilot.get_views(shortlist, skill_columns)
    unclassified = sorted(set(skill_columns) - set(views["six_categories"]))
    if unclassified:
        print(f"Warning: {len(unclassified)} matrix skills are excluded from both views "
              "because they are not included in the six shortlist categories: "
              + ", ".join(unclassified))

    metadata = pd.read_csv(
        pilot.METADATA_PATH, encoding="utf-8-sig",
        dtype={"description_group_id": str}, low_memory=False,
    ).drop_duplicates("description_group_id").set_index("description_group_id")
    listings = pd.read_csv(
        pilot.LISTINGS_PATH, usecols=["id", "description_group_id"],
        dtype={"id": str, "description_group_id": str}, encoding="utf-8-sig",
    )
    terms = pd.read_csv(
        pilot.SEARCH_TERMS_PATH, usecols=["id", "search_term"],
        dtype={"id": str}, encoding="utf-8-sig",
    )
    group_terms = (
        listings.merge(terms, on="id", how="left")
        .dropna(subset=["description_group_id", "search_term"])
        .drop_duplicates(["description_group_id", "search_term"])
        .groupby("description_group_id")["search_term"]
        .agg(lambda values: "; ".join(sorted(set(values.astype(str)))))
    )
    postings = pd.DataFrame({
        "description_group_id": matrix.description_group_id,
        "search_keywords": matrix.description_group_id.map(group_terms).fillna(""),
        "job_id": matrix.job_id.fillna(""),
        "job_family_for_interpretation": matrix.job_family.astype(str),
        "title_for_interpretation": matrix.description_group_id.map(metadata["title"]).fillna(""),
    })
    return matrix, postings, views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-support", type=float, default=DEFAULT_MIN_SUPPORT)
    parser.add_argument("--min-skills", type=int, default=DEFAULT_MIN_SKILLS)
    parser.add_argument("--max-skills", type=int, default=DEFAULT_MAX_SKILLS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    matrix, postings, views = load_inputs()
    matrix_skills = [
        column for column in matrix.columns
        if column not in {"job_id", "description_group_id", "job_family"}
    ]
    excluded = sorted(set(matrix_skills) - set(views["six_categories"]))
    profiles, assignments, coverage, summaries = [], [], [], []
    for view, columns in views.items():
        result = build_view_results(
            view, matrix[columns], postings,
            args.min_support, args.min_skills, args.max_skills,
        )
        profiles.append(result[0])
        assignments.append(result[1])
        coverage.append(result[2])
        summaries.append({
            **result[3],
            "matrix_skill_columns": len(matrix_skills),
            "skills_excluded_from_both_views": "; ".join(excluded),
        })
        print(
            f"{view}: {len(columns)} skills, {result[3]['clusters']} clusters, "
            f"{result[3]['groups_in_at_least_one_cluster']}/{len(matrix)} groups matched."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(profiles, ignore_index=True).to_csv(args.output_dir / "subspace_profiles.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(args.output_dir / "subspace_memberships.csv", index=False)
    pd.concat(coverage, ignore_index=True).to_csv(args.output_dir / "subspace_coverage.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output_dir / "subspace_summary.csv", index=False)
    print(f"Outputs written under: {args.output_dir}")


if __name__ == "__main__":
    main()