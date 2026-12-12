"""RQ3 clustering on the new matrices.

Run from the project root: python scripts\\13_rq3_clustering_pilot_method2.py
"""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances, silhouette_score
from threadpoolctl import threadpool_limits

comparison = importlib.import_module("11_rq3_pca_comparison")
subspace = comparison.subspace
pilot = comparison.pilot

INPUT_DIR = pilot.ROOT / "outputs" / "13_new_data"
OUTPUT_DIR = pilot.ROOT / "outputs" / "13_rq3_clustering"
METADATA_COLUMNS = ["job_id", "description_group_id", "job_family"]


def load_new_inputs(input_dir: Path):
    dictionary = pd.read_csv(input_dir / "final_skill_dictionary.csv", encoding="utf-8-sig")
    if dictionary[["canonical_skill", "category"]].isna().any().any():
        raise ValueError("The dictionary contains missing skill names or categories.")
    dictionary = dictionary.copy()
    dictionary["column"] = dictionary["canonical_skill"].map(pilot.slug)
    if dictionary["column"].duplicated().any():
        raise ValueError("Dictionary skill names produce duplicate matrix column names.")
    categories = dictionary.set_index("column")["category"]
    matrices = {}
    views = None
    for level in ("description", "listing"):
        matrix = pd.read_csv(
            input_dir / f"job_skill_matrix_{level}_level.csv",
            encoding="utf-8-sig", dtype={"job_id": str, "description_group_id": str},
            low_memory=False,
        )
        if not set(METADATA_COLUMNS).issubset(matrix.columns):
            raise ValueError(f"{level}: expected job_id, description_group_id and job_family.")
        if matrix[METADATA_COLUMNS].isna().any().any() or matrix.job_id.duplicated().any():
            raise ValueError(f"{level}: metadata must be present and job_id must be unique.")
        if level == "description" and matrix.description_group_id.duplicated().any():
            raise ValueError("Description-level description_group_id values must be unique.")
        columns = [c for c in matrix.columns if c not in METADATA_COLUMNS]
        if not columns or matrix.columns.has_duplicates:
            raise ValueError(f"{level}: expected unique skill columns.")
        unknown = sorted(set(columns) - set(categories.index))
        if unknown:
            raise ValueError(f"{level}: matrix skills missing from dictionary: {unknown}")
        values = matrix[columns]
        if values.isna().any().any() or not values.isin([0, 1]).all().all():
            raise ValueError(f"{level}: skill columns must contain only 0/1 values.")
        current_views = {
            "four_categories": [c for c in columns if categories[c] in pilot.FOUR_CATEGORIES],
            "six_categories": [c for c in columns if categories[c] in pilot.SIX_CATEGORIES],
        }
        excluded = sorted(set(columns) - set(current_views["six_categories"]))
        if excluded:
            raise ValueError(f"{level}: matrix skills have unrecognized categories: {excluded}")
        if any(not cols for cols in current_views.values()):
            raise ValueError(f"{level}: a category view has no skills.")
        if views is not None and current_views != views:
            raise ValueError("Description and listing matrices must have the same ordered skill views.")
        views = current_views
        matrices[level] = matrix
    return matrices, views


def best_runs(metrics: pd.DataFrame) -> pd.DataFrame:
    """Choose one run per level/view by silhouette, then ARI stability."""
    valid = metrics[
        metrics.silhouette_tfidf.notna() & metrics.mean_pairwise_ari_stability.notna()
        & (metrics.actual_clusters_best_run == metrics.k)
    ]
    expected = metrics[["data_level", "category_view"]].drop_duplicates()
    result = (
        valid.sort_values(
            ["data_level", "category_view", "silhouette_tfidf",
             "mean_pairwise_ari_stability", "k", "method"],
            ascending=[True, True, False, False, True, True], kind="stable",
        )
        .drop_duplicates(["data_level", "category_view"])
        .reset_index(drop=True)
    )
    if len(result) != len(expected):
        raise ValueError("A level/view has no run with valid silhouette, ARI and all requested clusters.")
    return result


def cluster_profiles(binary: pd.DataFrame, families: pd.Series, labels: np.ndarray) -> pd.DataFrame:
    """Build transparent, skill-based cluster labels and supporting prevalence."""
    if len(binary) != len(labels) or len(families) != len(labels):
        raise ValueError("Skills, families and cluster labels must have matching rows.")
    overall = binary.mean(axis=0)
    records = []
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        share = binary.loc[mask].mean(axis=0)
        common = share.sort_values(ascending=False, kind="stable")
        # Favor frequent skills that distinguish this cluster from the dataset.
        distinct = (share - overall).where(share >= 0.15).dropna()
        distinct = distinct[distinct > 0].sort_values(ascending=False, kind="stable")
        name_skills = list(distinct.head(3).index)
        if not name_skills:
            name_skills = list(common[common > 0].head(3).index)
        family_counts = families.loc[mask].value_counts()
        records.append({
            "cluster": int(cluster),
            "suggested_name": " + ".join(name_skills) if name_skills else "No observed skills",
            "rows": int(mask.sum()),
            "common_skills": "; ".join(
                f"{skill} ({value:.1%})" for skill, value in common.head(8).items() if value > 0
            ),
            "distinctive_skills": "; ".join(
                f"{skill} (cluster {share[skill]:.1%}; overall {overall[skill]:.1%})"
                for skill in distinct.head(8).index
            ),
            "largest_job_family": family_counts.index[0],
            "largest_family_share": family_counts.iloc[0] / int(mask.sum()),
            "family_counts": "; ".join(f"{name}: {count}" for name, count in family_counts.items()),
        })
    return pd.DataFrame(records)


def profiles_for_run(matrix: pd.DataFrame, columns: list[str], selected: pd.DataFrame) -> pd.DataFrame:
    aligned = matrix[["job_id"]].merge(
        selected[["job_id", "cluster"]], on="job_id", how="left", validate="one_to_one"
    )
    if aligned.cluster.isna().any() or len(selected) != len(matrix):
        raise ValueError("Selected run must assign every job exactly once.")
    return cluster_profiles(matrix[columns], matrix.job_family, aligned.cluster.to_numpy())


def pca_review_rows(
    matrix: pd.DataFrame, binary: pd.DataFrame, coordinates: np.ndarray, labels: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Review closest competing clusters and largest assigned-center distances."""
    clusters, inverse = np.unique(labels, return_inverse=True)
    if len(clusters) < 2 or len(matrix) != len(labels) or len(binary) != len(labels):
        raise ValueError("PCA review requires matching rows and at least two clusters.")
    counts = np.bincount(inverse)
    centers = np.zeros((len(clusters), coordinates.shape[1]), dtype=np.float64)
    np.add.at(centers, inverse, coordinates)
    centers /= counts[:, None]
    distances = np.sqrt(np.maximum(
        np.square(coordinates).sum(axis=1)[:, None]
        + np.square(centers).sum(axis=1)[None, :]
        - 2 * coordinates @ centers.T, 0,
    ))
    assigned_distance = distances[np.arange(len(labels)), inverse]
    alternatives = distances.copy()
    alternatives[np.arange(len(labels)), inverse] = np.inf
    alternate = alternatives.argmin(axis=1)
    alternate_distance = alternatives[np.arange(len(labels)), alternate]
    gap = (alternate_distance - assigned_distance) / np.maximum(alternate_distance, 1e-12)
    if np.any(gap < -1e-5):
        warnings.warn(
            "Some saved labels are not nearest to their reconstructed PCA centers; "
            "negative review gaps indicate those cases.", RuntimeWarning,
        )
    values = binary.to_numpy(dtype=bool)
    columns = binary.columns.to_numpy()
    frame = matrix[METADATA_COLUMNS].copy()
    frame["assigned_cluster"] = labels
    frame["closest_alternative_cluster"] = clusters[alternate]
    frame["distance_to_assigned_cluster"] = assigned_distance
    frame["distance_to_alternative_cluster"] = alternate_distance
    frame["relative_distance_gap"] = gap
    frame["matched_skills"] = ["; ".join(columns[row]) for row in values]
    boundary = frame.sort_values("relative_distance_gap", kind="stable").head(math.ceil(len(frame) * 0.10))
    low_fit = frame.sort_values("distance_to_assigned_cluster", ascending=False, kind="stable").head(
        math.ceil(len(frame) * 0.05)
    )
    return boundary, low_fit


def hierarchical_sample(matrix: pd.DataFrame, binary: pd.DataFrame):
    rng = np.random.default_rng(pilot.SEED)
    selected = []
    for _, group in matrix.groupby("job_family", sort=True):
        indexes = group.index.to_numpy()
        selected.extend(rng.choice(indexes, size=min(len(indexes), pilot.HIERARCHICAL_PER_FAMILY),
                                   replace=False))
    selected = np.sort(np.asarray(selected, dtype=int))
    distances = pairwise_distances(binary.iloc[selected].to_numpy(dtype=bool), metric="jaccard")
    metrics, assignments = [], []
    for k in pilot.HIERARCHICAL_K_VALUES:
        if k >= len(selected):
            continue
        labels = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(distances)
        purity, nmi = pilot.family_alignment(labels, matrix.job_family.iloc[selected].astype(str).to_numpy())
        metrics.append({
            "k": k, "sampled_rows": len(selected),
            "jaccard_silhouette": float(silhouette_score(distances, labels, metric="precomputed")),
            "family_purity_after_clustering": purity, "family_nmi_after_clustering": nmi,
        })
        assignment = matrix.iloc[selected][METADATA_COLUMNS].copy()
        assignment.insert(0, "k", k)
        assignment["cluster"] = labels
        assignments.append(assignment)
    return pd.DataFrame(metrics), pd.concat(assignments, ignore_index=True)


def write_names(profiles: pd.DataFrame, winners: pd.DataFrame, output: Path) -> None:
    lines = [
        "# Suggested cluster names", "",
        "Each section selects the highest common-space TF-IDF silhouette for its "
        "matrix level and category view; mean pairwise ARI stability breaks exact ties.",
        "Names are automatic skill combinations, not validated job titles. Cluster IDs "
        "are specific to each run and may change if inputs or settings change.", "",
    ]
    for winner in winners.itertuples(index=False):
        subset = profiles[
            profiles.data_level.eq(winner.data_level)
            & profiles.category_view.eq(winner.category_view)
        ]
        lines += [
            f"## {winner.data_level} / {winner.category_view}", "",
            f"{winner.method}, k={winner.k}, best seed={winner.best_seed}, "
            f"silhouette={winner.silhouette_tfidf:.4f}, "
            f"ARI stability={winner.mean_pairwise_ari_stability:.4f}.", "",
            "| Cluster | Suggested skill-based name | Rows | Common skills |",
            "|---:|---|---:|---|",
        ]
        for row in subset.itertuples(index=False):
            name = row.suggested_name.replace("|", "\\|")
            common = row.common_skills.replace("|", "\\|")
            lines.append(f"| {row.cluster} | {name} | {row.rows} | {common} |")
        lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--min-support", type=float, default=subspace.DEFAULT_MIN_SUPPORT)
    parser.add_argument("--min-skills", type=int, default=subspace.DEFAULT_MIN_SKILLS)
    parser.add_argument("--max-skills", type=int, default=subspace.DEFAULT_MAX_SKILLS)
    args = parser.parse_args()
    matrices, views = load_new_inputs(args.input_dir)
    metric_rows, pair_rows, assignments = [], [], []
    subspace_profiles, subspace_memberships, subspace_coverage, subspace_summaries = [], [], [], []
    hier_metrics, hier_assignments = [], []
    boundary_reviews, low_fit_reviews = [], []

    with threadpool_limits(limits=1):
        for level, matrix in matrices.items():
            for view, columns in views.items():
                binary = matrix[columns]
                tfidf, coordinates, variance = comparison.representations(binary, pilot.N_COMPONENTS, pilot.SEED)
                sample_indices = np.sort(np.random.default_rng(pilot.SEED).choice(
                    len(matrix), size=min(pilot.SILHOUETTE_SAMPLE, len(matrix)), replace=False
                ))
                context = {"data_level": level, "category_view": view}
                for k in pilot.K_VALUES:
                    if k >= len(matrix):
                        raise ValueError(f"{level}: k={k} requires more rows.")
                    seeds = [pilot.SEED + run * 97 + k for run in range(pilot.KMEANS_RUNS)]
                    for method, scores in coordinates.items():
                        metrics, pairs, labels = comparison.evaluate_coordinates(
                            tfidf, scores, k, seeds, sample_indices
                        )
                        metric_rows.append({
                            **context, "method": method, "rows": len(matrix),
                            "skill_columns": len(columns), "components": scores.shape[1],
                            "variance_captured": variance[method], **metrics,
                        })
                        pair_rows.extend({**context, "method": method, "k": k, **row} for row in pairs)
                        assignment = matrix[METADATA_COLUMNS].copy()
                        assignment.insert(0, "k", k)
                        assignment.insert(0, "method", method)
                        assignment.insert(0, "category_view", view)
                        assignment.insert(0, "data_level", level)
                        assignment["cluster"] = labels
                        assignments.append(assignment)
                        if level == "description" and method == "PCA" and k == 15:
                            boundary, low_fit = pca_review_rows(matrix, binary, scores, labels)
                            boundary.insert(0, "category_view", view)
                            low_fit.insert(0, "category_view", view)
                            boundary_reviews.append(boundary)
                            low_fit_reviews.append(low_fit)
                        print(f"{level} {view} {method} k={k}: "
                              f"silhouette={metrics['silhouette_tfidf']:.3f}, "
                              f"ARI={metrics['mean_pairwise_ari_stability']:.3f}", flush=True)

                postings = matrix[["description_group_id", "job_id"]].copy()
                postings["job_family_for_interpretation"] = matrix.job_family
                postings["title_for_interpretation"] = ""
                profiles, membership, coverage, summary = subspace.build_view_results(
                    view, binary, postings, args.min_support, args.min_skills, args.max_skills
                )
                # The shared helper calls every row a description group. In the
                # listing matrix a description group can have multiple rows.
                profiles = profiles.rename(columns={
                    "description_groups": "rows",
                    "support_all_groups": "support_all_rows",
                })
                summary = {
                    key.replace("description_groups", "rows").replace("groups_", "rows_"): value
                    for key, value in summary.items()
                }
                for frame in (profiles, membership, coverage):
                    frame.insert(0, "data_level", level)
                subspace_profiles.append(profiles)
                subspace_memberships.append(membership)
                subspace_coverage.append(coverage)
                subspace_summaries.append({"data_level": level, **summary})

                hm, ha = hierarchical_sample(matrix, binary)
                for frame in (hm, ha):
                    frame.insert(0, "category_view", view)
                    frame.insert(0, "data_level", level)
                hier_metrics.append(hm)
                hier_assignments.append(ha)
                print(f"{level} {view}: {summary['clusters']} overlapping subspaces; "
                      f"{summary['rows_unmatched']} unmatched.", flush=True)

    metrics = pd.DataFrame(metric_rows)
    all_assignments = pd.concat(assignments, ignore_index=True)
    winners = best_runs(metrics)
    named_profiles = []
    for winner in winners.itertuples(index=False):
        matrix = matrices[winner.data_level]
        selected = all_assignments[
            all_assignments.data_level.eq(winner.data_level)
            & all_assignments.category_view.eq(winner.category_view)
            & all_assignments.method.eq(winner.method)
            & all_assignments.k.eq(winner.k)
        ]
        profiles = profiles_for_run(matrix, views[winner.category_view], selected)
        profiles.insert(0, "k", winner.k)
        profiles.insert(0, "method", winner.method)
        profiles.insert(0, "category_view", winner.category_view)
        profiles.insert(0, "data_level", winner.data_level)
        named_profiles.append(profiles)

    fixed_profiles = []
    for view, columns in views.items():
        selected = all_assignments[
            all_assignments.data_level.eq("description")
            & all_assignments.category_view.eq(view)
            & all_assignments.method.eq("PCA")
            & all_assignments.k.eq(15)
        ]
        profiles = profiles_for_run(matrices["description"], columns, selected)
        profiles.insert(0, "k", 15)
        profiles.insert(0, "method", "PCA")
        profiles.insert(0, "category_view", view)
        profiles.insert(0, "data_level", "description")
        fixed_profiles.append(profiles)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "comparison_metrics.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(args.output_dir / "pairwise_stability.csv", index=False)
    all_assignments.to_csv(args.output_dir / "assignments.csv", index=False)
    winners.to_csv(args.output_dir / "selected_runs.csv", index=False)
    names = pd.concat(named_profiles, ignore_index=True)
    names.to_csv(args.output_dir / "selected_cluster_profiles.csv", index=False)
    pd.concat(fixed_profiles, ignore_index=True).to_csv(
        args.output_dir / "pca_k15_description_profiles.csv", index=False
    )
    pd.concat(boundary_reviews, ignore_index=True).to_csv(
        args.output_dir / "pca_k15_boundary_review.csv", index=False
    )
    pd.concat(low_fit_reviews, ignore_index=True).to_csv(
        args.output_dir / "pca_k15_low_fit_review.csv", index=False
    )
    write_names(names, winners, args.output_dir / "cluster_names.md")
    pd.concat(subspace_profiles, ignore_index=True).to_csv(args.output_dir / "subspace_profiles.csv", index=False)
    pd.concat(subspace_memberships, ignore_index=True).to_csv(args.output_dir / "subspace_memberships.csv", index=False)
    pd.concat(subspace_coverage, ignore_index=True).to_csv(args.output_dir / "subspace_coverage.csv", index=False)
    pd.DataFrame(subspace_summaries).to_csv(args.output_dir / "subspace_summary.csv", index=False)
    pd.concat(hier_metrics, ignore_index=True).to_csv(args.output_dir / "hierarchical_metrics.csv", index=False)
    pd.concat(hier_assignments, ignore_index=True).to_csv(args.output_dir / "hierarchical_assignments.csv", index=False)
    for level in matrices:
        for view in views:
            comparison.plot_comparison(
                metrics[metrics.data_level.eq(level)], view,
                args.output_dir / f"comparison_{level}_{view}.png",
            )
    print(f"Outputs written under: {args.output_dir}")


if __name__ == "__main__":
    main()