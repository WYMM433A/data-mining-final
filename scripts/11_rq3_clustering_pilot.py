"""Exploratory RQ3 clustering using current data, without changing the matrix.

K-means is run on all description groups after TF-IDF weighting and randomized
SVD. Jaccard average-linkage clustering is run on a stratified sample because
full agglomerative clustering is expensive at this dataset size.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATRIX_DIR = ROOT / "outputs" / "09_job_skill_matrix"
OUTPUT_DIR = ROOT / "outputs" / "11_rq3_clustering_pilot"
MATRIX_PATH = MATRIX_DIR / "job_skill_matrix_description_level.csv"
SHORTLIST_PATH = MATRIX_DIR / "skill_shortlist_final.csv"
METADATA_PATH = MATRIX_DIR / "job_metadata.csv"
LISTINGS_PATH = ROOT / "outputs" / "04_text_cleaning_and_groups" / "jobs_listing.csv"
SEARCH_TERMS_PATH = ROOT / "outputs" / "00_source_profile" / "job_search_terms.csv"

SEED = 42
K_VALUES = [5, 8, 10, 12, 15]
N_COMPONENTS = 30
KMEANS_RUNS = 3
KMEANS_MAX_ITER = 70
SILHOUETTE_SAMPLE = 600
HIERARCHICAL_PER_FAMILY = 40
HIERARCHICAL_K_VALUES = [5, 8, 10, 12, 15]
FOUR_CATEGORIES = {
    "Programming Languages",
    "Frameworks & Libraries",
    "Platforms & Infrastructure",
    "Software & Tools",
}
SIX_CATEGORIES = FOUR_CATEGORIES | {"Technical Concepts", "Technical Practices"}


def slug(skill: str) -> str:
    '''Skill name normalization because descrption matrix and shortlist uses different names'''
    return str(skill).replace(" ", "_").replace("/", "-")


def get_views(shortlist: pd.DataFrame, stored_columns: list[str]) -> dict[str, list[str]]:
    '''returns a dict of {'four_categories':[skills], 'six_categories':[skills]}'''
    by_category: dict[str, list[str]] = {}
    for row in shortlist.loc[shortlist.mining_status.eq("include")].to_dict("records"):
        column = slug(row["canonical_skill"])
        if column in stored_columns:
            by_category.setdefault(row["category"], []).append(column)
    by_category = {key: sorted(set(value)) for key, value in by_category.items()}
    return {
        "four_categories": [
            col for col in stored_columns
            if any(col in by_category.get(cat, []) for cat in FOUR_CATEGORIES)
        ],
        "six_categories": [
            col for col in stored_columns
            if any(col in by_category.get(cat, []) for cat in SIX_CATEGORIES)
        ],
    }


def randomized_svd_scores(x: np.ndarray, dimensions: int, seed: int):
    """Return SVD coordinates using a randomized range finder in NumPy."""
    n, p = x.shape
    width = min(dimensions + 10, min(n, p))
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((p, width))
    y = x @ omega
    for _ in range(2):
        y = x @ (x.T @ y)
    q, _ = np.linalg.qr(y, mode="reduced")
    b = q.T @ x
    uhat, singular_values, _ = np.linalg.svd(b, full_matrices=False)
    used = min(dimensions, len(singular_values))
    scores = (q @ uhat[:, :used]) * singular_values[:used]
    explained_approx = float(np.square(singular_values[:used]).sum() / np.square(x).sum())
    return scores.astype(np.float32), explained_approx


def tfidf_matrix(binary: np.ndarray) -> np.ndarray:
    document_frequency = binary.sum(axis=0)
    idf = np.log((len(binary) + 1) / (document_frequency + 1)) + 1
    weighted = binary.astype(np.float32) * idf.astype(np.float32)
    norms = np.linalg.norm(weighted, axis=1)
    return np.divide(
        weighted,
        norms[:, None],
        out=np.zeros_like(weighted),
        where=norms[:, None] > 0,
    )


def kmeans_plus_plus(x: np.ndarray, k: int, seed: int):
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(x)))
    centers = [x[first].copy()]
    closest = np.square(x - centers[0]).sum(axis=1)
    for _ in range(1, k):
        total = closest.sum()
        if total <= 0:
            candidate = int(rng.integers(0, len(x)))
        else:
            candidate = int(rng.choice(len(x), p=closest / total))
        centers.append(x[candidate].copy())
        distance = np.square(x - centers[-1]).sum(axis=1)
        closest = np.minimum(closest, distance)
    return np.asarray(centers, dtype=np.float32)


def run_kmeans(x: np.ndarray, k: int, seed: int):
    centers = kmeans_plus_plus(x, k, seed)
    labels = np.zeros(len(x), dtype=np.int32)
    for _ in range(KMEANS_MAX_ITER):
        distances = (
            np.square(x).sum(axis=1)[:, None]
            + np.square(centers).sum(axis=1)[None, :]
            - 2 * (x @ centers.T)
        )
        new_labels = distances.argmin(axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = x[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
        # K-means++ avoids most empty clusters; reseed any that remain.
        for cluster in range(k):
            if not np.any(labels == cluster):
                centers[cluster] = x[int(np.random.default_rng(seed + cluster).integers(0, len(x)))]
    inertia = float(np.square(x - centers[labels]).sum())
    return labels, centers, inertia


def adjusted_rand_index(left: np.ndarray, right: np.ndarray) -> float:
    left_ids, left_inv = np.unique(left, return_inverse=True)
    right_ids, right_inv = np.unique(right, return_inverse=True)
    table = np.zeros((len(left_ids), len(right_ids)), dtype=np.int64)
    np.add.at(table, (left_inv, right_inv), 1)
    choose2 = lambda a: a * (a - 1) / 2
    sum_cells = choose2(table).sum()
    sum_rows = choose2(table.sum(axis=1)).sum()
    sum_cols = choose2(table.sum(axis=0)).sum()
    total = choose2(len(left))
    expected = (sum_rows * sum_cols / total) if total else 0
    maximum = (sum_rows + sum_cols) / 2
    denominator = maximum - expected
    return float((sum_cells - expected) / denominator) if denominator else 1.0


def silhouette_score_sample(x: np.ndarray, labels: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    sample_size = min(SILHOUETTE_SAMPLE, len(x))
    indices = np.sort(rng.choice(len(x), sample_size, replace=False))
    sample = x[indices].astype(np.float32, copy=False)
    lab = labels[indices]
    norms = np.square(sample).sum(axis=1)
    distances = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * sample @ sample.T, 0))
    values = []
    unique_labels = np.unique(lab)
    for i, label in enumerate(lab):
        own = lab == label
        own_count = int(own.sum())
        if own_count <= 1:
            continue
        a = float(distances[i, own].sum() / (own_count - 1))
        b = min(
            float(distances[i, lab == other].mean())
            for other in unique_labels if other != label and np.any(lab == other)
        )
        values.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(values)) if values else 0.0


def family_alignment(labels: np.ndarray, families: np.ndarray) -> tuple[float, float]:
    clusters, c_inv = np.unique(labels, return_inverse=True)
    fams, f_inv = np.unique(families, return_inverse=True)
    table = np.zeros((len(clusters), len(fams)), dtype=np.int64)
    np.add.at(table, (c_inv, f_inv), 1)
    n = table.sum()
    purity = table.max(axis=1).sum() / n if n else 0.0
    row_totals, col_totals = table.sum(axis=1), table.sum(axis=0)
    mi = 0.0
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            cell = table[i, j]
            if cell:
                mi += (cell / n) * math.log((cell * n) / (row_totals[i] * col_totals[j]))
    h_c = -sum((v / n) * math.log(v / n) for v in row_totals if v) if n else 0
    h_f = -sum((v / n) * math.log(v / n) for v in col_totals if v) if n else 0
    nmi = mi / math.sqrt(h_c * h_f) if h_c and h_f else 0.0
    return float(purity), float(nmi)


def sample_hierarchical_rows(matrix: pd.DataFrame) -> np.ndarray:
    rng = random.Random(SEED)
    selected = []
    for _, group in matrix.groupby("job_family", sort=True):
        indexes = list(group.index)
        rng.shuffle(indexes)
        selected.extend(indexes[:HIERARCHICAL_PER_FAMILY])
    return np.asarray(sorted(selected), dtype=np.int64)


def average_linkage_jaccard(binary: np.ndarray, desired_k: list[int]):
    n = len(binary)
    masks = []
    for row in binary:
        mask = 0
        for j in np.flatnonzero(row):
            mask |= 1 << int(j)
        masks.append(mask)
    distances = np.ones((2 * n, 2 * n), dtype=np.float32)
    np.fill_diagonal(distances, 0)
    counts = binary.sum(axis=1).astype(int)
    for i in range(n):
        for j in range(i + 1, n):
            common = (masks[i] & masks[j]).bit_count()
            union = counts[i] + counts[j] - common
            distance = 1 - (common / union if union else 0)
            distances[i, j] = distances[j, i] = distance

    active = list(range(n))
    sizes = {i: 1 for i in range(n)}
    members = {i: [i] for i in range(n)}
    snapshots = {}
    next_id = n
    desired = set(desired_k)
    while len(active) > min(desired):
        sub = distances[np.ix_(active, active)].copy()
        np.fill_diagonal(sub, np.inf)
        pos_a, pos_b = np.unravel_index(np.argmin(sub), sub.shape)
        a, b = active[pos_a], active[pos_b]
        new = next_id
        next_id += 1
        others = [x for x in active if x not in (a, b)]
        combined_size = sizes[a] + sizes[b]
        for other in others:
            d = (
                sizes[a] * distances[a, other] + sizes[b] * distances[b, other]
            ) / combined_size
            distances[new, other] = distances[other, new] = d
        members[new] = members[a] + members[b]
        sizes[new] = combined_size
        active = others + [new]
        if len(active) in desired:
            labels = np.empty(n, dtype=np.int32)
            for cluster_label, cluster_id in enumerate(active):
                labels[members[cluster_id]] = cluster_label
            snapshots[len(active)] = labels
    if n in desired:
        snapshots[n] = np.arange(n, dtype=np.int32)
    return snapshots


def main() -> None:
    matrix = pd.read_csv(MATRIX_PATH, encoding="utf-8-sig", low_memory=False)
    metadata = pd.read_csv(METADATA_PATH, encoding="utf-8-sig", low_memory=False)
    listings = pd.read_csv(LISTINGS_PATH, usecols=["id", "description_group_id"], encoding="utf-8-sig")
    search_terms = pd.read_csv(SEARCH_TERMS_PATH, usecols=["id", "search_term"], encoding="utf-8-sig")
    shortlist = pd.read_csv(SHORTLIST_PATH, encoding="utf-8-sig")
    meta_cols = {"job_id", "description_group_id", "job_family"}
    matrix_skill_columns = [col for col in matrix.columns if col not in meta_cols]
    if not matrix_skill_columns:
        raise ValueError(f"No skill columns found in {MATRIX_PATH}")
    views = get_views(shortlist, matrix_skill_columns)
    views["all_matrix_skills"] = matrix_skill_columns

    metadata = metadata.copy()
    metadata["description_group_id"] = metadata.description_group_id.astype(str)
    metadata = metadata.drop_duplicates("description_group_id").set_index("description_group_id")
    group_ids = matrix.description_group_id.astype(str).tolist()
    listings["id"] = listings.id.astype(str)
    search_terms["id"] = search_terms.id.astype(str)
    group_terms = (
        listings.merge(search_terms, on="id", how="left")
        .dropna(subset=["search_term"])
        .assign(description_group_id=lambda df: df.description_group_id.astype(str))
        .drop_duplicates(["description_group_id", "search_term"])
        .groupby("description_group_id")["search_term"]
        .agg(lambda values: "; ".join(sorted(set(values.astype(str)))))
        .to_dict()
    )
    terms_by_group = [group_terms.get(group_id, "") for group_id in group_ids]
    titles = [str(metadata.loc[g, "title"]) if g in metadata.index else "" for g in group_ids]
    job_ids = [str(metadata.loc[g, "job_id"]) if g in metadata.index else "" for g in group_ids]
    families = matrix.job_family.astype(str).to_numpy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_manifest = {
        view: {"skill_columns": len(columns), "columns": columns}
        for view, columns in views.items()
    }
    (OUTPUT_DIR / "clustering_feature_columns.json").write_text(
        json.dumps(feature_manifest, indent=2),
        encoding="utf-8",
    )
    metrics_all, profiles_all, assignments_all, hier_profiles, hier_metrics, hier_assignments = [], [], [], [], [], []
    profiles_k12, assignments_k12 = [], []
    boundary_review_k12, outlier_review_k12 = [], []

    for view, columns in views.items():
        binary = matrix[columns].to_numpy(dtype=np.uint8, copy=True)
        tfidf = tfidf_matrix(binary)
        scores, explained = randomized_svd_scores(tfidf, N_COMPONENTS, SEED)
        print(f"{view}: {binary.shape[1]} skills; SVD variance captured about {explained:.1%}.")

        best_by_k = {}
        metric_records = []
        run_labels_by_k = {}
        for k in K_VALUES:
            runs = [
                run_kmeans(scores, k, SEED + run * 97 + k)
                for run in range(KMEANS_RUNS)
            ]
            best = min(runs, key=lambda result: result[2])
            labels, centers, inertia = best
            run_labels_by_k[k] = [result[0] for result in runs]
            silhouette = silhouette_score_sample(scores, labels, SEED + k)
            purity, nmi = family_alignment(labels, families)
            stability = [
                adjusted_rand_index(runs[i][0], runs[j][0])
                for i in range(len(runs)) for j in range(i + 1, len(runs))
            ]
            metric_records.append({
                "category_view": view,
                "algorithm": "TF-IDF + randomized SVD + K-means",
                "k": k,
                "description_groups": len(matrix),
                "skill_columns": len(columns),
                "svd_dimensions": scores.shape[1],
                "approx_explained_variance": round(explained, 4),
                "best_run_inertia": round(inertia, 3),
                "sampled_silhouette_euclidean_svd": round(silhouette, 4),
                "mean_pairwise_run_ARI_stability": round(float(np.mean(stability)), 4),
                "family_purity_after_clustering": round(purity, 4),
                "family_NMI_after_clustering": round(nmi, 4),
                "cluster_sizes": ";".join(str(int((labels == c).sum())) for c in range(k)),
            })
            best_by_k[k] = (labels, centers, inertia)
            print(f"  k={k}: silhouette={silhouette:.3f}, stability ARI={np.mean(stability):.3f}")
        metrics_all.extend(metric_records)

        overall_share = binary.mean(axis=0)
        labels12, centers12, _ = best_by_k[12]
        center_distances = (
            np.square(scores).sum(axis=1)[:, None]
            + np.square(centers12).sum(axis=1)[None, :]
            - 2 * scores @ centers12.T
        )
        center_distances = np.sqrt(np.maximum(center_distances, 0))
        cluster_family_names = {}
        for cluster in range(12):
            member_idx = np.flatnonzero(labels12 == cluster)
            if len(member_idx):
                cluster_family_names[cluster] = pd.Series(
                    families[member_idx]
                ).value_counts().index[0]

        boundary_rows = []
        outlier_rows = []
        for row_i in range(len(matrix)):
            nearest_two = np.argsort(center_distances[row_i])[:2]
            assigned, alternate = int(nearest_two[0]), int(nearest_two[1])
            nearest_distance = float(center_distances[row_i, assigned])
            second_distance = float(center_distances[row_i, alternate])
            margin = (second_distance - nearest_distance) / max(second_distance, 1e-12)
            common = np.flatnonzero(binary[row_i])
            base = {
                "category_view": view,
                "description_group_id": group_ids[row_i],
                "job_id": job_ids[row_i],
                "title": titles[row_i],
                "job_family_for_interpretation": families[row_i],
                "assigned_cluster": assigned,
                "assigned_cluster_main_family": cluster_family_names.get(assigned, ""),
                "closest_alternative_cluster": alternate,
                "alternative_cluster_main_family": cluster_family_names.get(alternate, ""),
                "distance_to_assigned_cluster": round(nearest_distance, 5),
                "distance_to_alternative_cluster": round(second_distance, 5),
                "relative_distance_gap": round(margin, 5),
                "matched_skills": "; ".join(columns[i] for i in common),
            }
            boundary_rows.append(base)
            outlier_rows.append(base)
        boundary_rows.sort(key=lambda row: row["relative_distance_gap"])
        outlier_rows.sort(
            key=lambda row: row["distance_to_assigned_cluster"], reverse=True
        )
        boundary_review_k12.extend(boundary_rows[: max(1, math.ceil(len(boundary_rows) * 0.10))])
        outlier_review_k12.extend(outlier_rows[: max(1, math.ceil(len(outlier_rows) * 0.05))])

        for k, target_profiles, target_assignments, assignment_column in (
            (8, profiles_all, assignments_all, "cluster_k8"),
            (12, profiles_k12, assignments_k12, "cluster_k12"),
        ):
            labels, centers, inertia = best_by_k[k]
            for cluster in range(k):
                member_idx = np.flatnonzero(labels == cluster)
                if not len(member_idx):
                    continue
                share = binary[member_idx].mean(axis=0)
                lift = share / np.maximum(overall_share, 1e-9)
                distinctive = np.argsort(lift)[::-1]
                distinctive = [i for i in distinctive if share[i] >= 0.10][:10]
                common = np.argsort(share)[::-1][:10]
                cluster_families = pd.Series(families[member_idx]).value_counts()
                examples = []
                center = centers[cluster]
                distances = np.square(scores[member_idx] - center).sum(axis=1)
                for local in np.argsort(distances)[:5]:
                    row_i = member_idx[local]
                    examples.append(
                        f"{matrix.iloc[row_i].description_group_id}: "
                        f"{titles[row_i]} [{families[row_i]}]"
                    )
                target_profiles.append({
                    "category_view": view,
                    "algorithm": "TF-IDF + randomized SVD + K-means",
                    "k": k,
                    "cluster": cluster,
                    "description_groups": len(member_idx),
                    "share_of_dataset": round(len(member_idx) / len(matrix), 4),
                    "largest_job_family_after_clustering": cluster_families.index[0],
                    "largest_family_share": round(cluster_families.iloc[0] / len(member_idx), 4),
                    "family_counts_after_clustering": "; ".join(
                        f"{fam}: {count}" for fam, count in cluster_families.items()
                    ),
                    "most_common_skills": "; ".join(
                        f"{columns[i]} ({share[i]:.0%})" for i in common if share[i] > 0
                    ),
                    "most_distinctive_skills": "; ".join(
                        f"{columns[i]} (cluster {share[i]:.0%}; overall {overall_share[i]:.0%}; lift {lift[i]:.1f})"
                        for i in distinctive
                    ),
                    "representative_postings": " | ".join(examples),
                })
            for row_i, cluster in enumerate(labels):
                target_assignments.append({
                    "category_view": view,
                    "description_group_id": group_ids[row_i],
                    "search_keywords": terms_by_group[row_i],
                    "job_id": job_ids[row_i],
                    "job_family_for_interpretation": families[row_i],
                    "title_for_interpretation": titles[row_i],
                    assignment_column: int(cluster),
                })

        sample_idx = sample_hierarchical_rows(matrix)
        sample_binary = binary[sample_idx]
        snapshots = average_linkage_jaccard(sample_binary, HIERARCHICAL_K_VALUES)
        for k, sample_labels in sorted(snapshots.items()):
            purity, nmi = family_alignment(sample_labels, families[sample_idx])
            binary_sample_share = sample_binary.mean(axis=0)
            for cluster in np.unique(sample_labels):
                loc = np.flatnonzero(sample_labels == cluster)
                skill_share = sample_binary[loc].mean(axis=0)
                lift = skill_share / np.maximum(binary_sample_share, 1e-9)
                distinctive = np.argsort(lift)[::-1]
                distinctive = [i for i in distinctive if skill_share[i] >= 0.15][:8]
                fam_counts = pd.Series(families[sample_idx][loc]).value_counts()
                hier_profiles.append({
                    "category_view": view,
                    "algorithm": "Jaccard average linkage (stratified sample)",
                    "sampled_groups": len(sample_idx),
                    "k": k,
                    "cluster": int(cluster),
                    "cluster_size": len(loc),
                    "largest_job_family_after_clustering": fam_counts.index[0],
                    "largest_family_share": round(fam_counts.iloc[0] / len(loc), 4),
                    "most_distinctive_skills": "; ".join(
                        f"{columns[i]} ({skill_share[i]:.0%}; lift {lift[i]:.1f})"
                        for i in distinctive
                    ),
                })
                if k == 8:
                    for local_i in loc:
                        row_i = sample_idx[local_i]
                        hier_assignments.append({
                            "category_view": view,
                            "algorithm": "Jaccard average linkage (stratified sample)",
                            "description_group_id": group_ids[row_i],
                            "search_keywords": terms_by_group[row_i],
                            "job_id": job_ids[row_i],
                            "job_family_for_interpretation": families[row_i],
                            "title_for_interpretation": titles[row_i],
                            "cluster_k8": int(cluster),
                        })
            if k in (5, 8, 10, 12, 15):
                hier_metrics.append({
                    "category_view": view,
                    "algorithm": "Jaccard average linkage (stratified sample)",
                    "sampled_groups": len(sample_idx),
                    "k": k,
                    "jaccard_silhouette": round(
                        jaccard_silhouette(sample_binary, sample_labels, SEED + k), 4
                    ),
                    "family_purity_after_clustering": round(purity, 4),
                    "family_NMI_after_clustering": round(nmi, 4),
                })
        print(f"{view}: average-linkage Jaccard sample completed ({len(sample_idx)} groups).")

    pd.DataFrame(metrics_all).to_csv(OUTPUT_DIR / "kmeans_k_selection_metrics.csv", index=False)
    pd.DataFrame(profiles_all).to_csv(OUTPUT_DIR / "kmeans_profiles_k8.csv", index=False)
    pd.DataFrame(assignments_all).to_csv(OUTPUT_DIR / "kmeans_assignments_k8.csv", index=False)
    pd.DataFrame(profiles_k12).to_csv(OUTPUT_DIR / "kmeans_profiles_k12.csv", index=False)
    pd.DataFrame(assignments_k12).to_csv(OUTPUT_DIR / "kmeans_assignments_k12.csv", index=False)
    assignments_k12_df = pd.DataFrame(assignments_k12)
    keyword_rows = []
    for (view, cluster), subset in assignments_k12_df.groupby(["category_view", "cluster_k12"]):
        cluster_size = subset.description_group_id.nunique()
        exploded = subset[["description_group_id", "search_keywords"]].copy()
        exploded["keyword"] = exploded.search_keywords.fillna("").str.split("; ")
        exploded = exploded.explode("keyword")
        exploded = exploded[exploded.keyword.ne("")].drop_duplicates(["description_group_id", "keyword"])
        counts = exploded.groupby("keyword").description_group_id.nunique().sort_values(ascending=False)
        for keyword, count in counts.items():
            keyword_rows.append({
                "category_view": view,
                "cluster": int(cluster),
                "keyword": keyword,
                "description_groups": int(count),
                "share_of_cluster": round(int(count) / cluster_size, 4) if cluster_size else 0,
            })
    family_rows = []
    for (view, cluster), subset in assignments_k12_df.groupby(["category_view", "cluster_k12"]):
        cluster_size = subset.description_group_id.nunique()
        counts = subset.groupby("job_family_for_interpretation").description_group_id.nunique().sort_values(ascending=False)
        for family, count in counts.items():
            family_rows.append({
                "category_view": view,
                "cluster": int(cluster),
                "job_family": family,
                "description_groups": int(count),
                "share_of_cluster": round(int(count) / cluster_size, 4) if cluster_size else 0,
            })
    wide_rows = []
    cluster_keys = sorted({(row["category_view"], row["cluster"]) for row in keyword_rows + family_rows})
    for view, cluster in cluster_keys:
        keywords = [row for row in keyword_rows if row["category_view"] == view and row["cluster"] == cluster]
        families_for_cluster = [row for row in family_rows if row["category_view"] == view and row["cluster"] == cluster]
        for rank in range(max(len(keywords), len(families_for_cluster))):
            keyword = keywords[rank] if rank < len(keywords) else {}
            family = families_for_cluster[rank] if rank < len(families_for_cluster) else {}
            wide_rows.append({
                "category_view": view,
                "cluster": cluster,
                "keyword": keyword.get("keyword", ""),
                "keyword_description_groups": keyword.get("description_groups", ""),
                "keyword_share_of_cluster": keyword.get("share_of_cluster", ""),
                "job_family": family.get("job_family", ""),
                "family_description_groups": family.get("description_groups", ""),
                "family_share_of_cluster": family.get("share_of_cluster", ""),
            })
    pd.DataFrame(wide_rows).to_csv(OUTPUT_DIR / "cluster_keyword_family_crosstab_k12.csv", index=False)
    for old_name in ("cluster_keyword_crosstab_k12.csv", "cluster_job_family_crosstab_k12.csv"):
        old_path = OUTPUT_DIR / old_name
        if old_path.exists():
            old_path.unlink()
    pd.DataFrame(boundary_review_k12).to_csv(
        OUTPUT_DIR / "kmeans_boundary_review_k12.csv", index=False
    )
    pd.DataFrame(outlier_review_k12).to_csv(
        OUTPUT_DIR / "kmeans_low_fit_review_k12.csv", index=False
    )
    pd.DataFrame(hier_profiles).to_csv(OUTPUT_DIR / "hierarchical_jaccard_sample_profiles.csv", index=False)
    pd.DataFrame(hier_metrics).to_csv(OUTPUT_DIR / "hierarchical_jaccard_sample_metrics.csv", index=False)
    pd.DataFrame(hier_assignments).to_csv(OUTPUT_DIR / "hierarchical_jaccard_sample_assignments_k8.csv", index=False)

    readme = f"""# RQ3 clustering pilot

Uses all {len(matrix):,} description groups for TF-IDF + randomized SVD + K-means,
and a stratified sample of {HIERARCHICAL_PER_FAMILY} groups per job family for
Jaccard average-linkage hierarchical clustering. The primary `all_matrix_skills`
view uses all {len(matrix_skill_columns)} skill columns in the current matrix, matching
the feature selection used by the RQ1 association-rule script. The four- and
six-category views are taxonomy-based comparisons with {len(views["four_categories"])}
and {len(views["six_categories"])} mapped skills. Job titles and job families are not
clustering features; they appear only afterward to help interpret clusters.

K-means tests k={", ".join(map(str, K_VALUES))} with {KMEANS_RUNS} random starts.
The k=8 profile files are for comparison and readability, not a claim that eight
clusters are best. Average-linkage uses the same k values on the hierarchical sample.
Silhouette and stability results are exploratory and should be read alongside the
cluster profiles, not used as automatic proof of real job types.

Files:

- clustering_feature_columns.json — exact feature names and counts used for each view.
- kmeans_k_selection_metrics.csv — inertia, sampled silhouette, run stability, and
  post-cluster family alignment for each k.
- kmeans_profiles_k8.csv — full-data k=8 cluster sizes, common/distinctive skills,
  and representative titles for interpretation.
- kmeans_assignments_k8.csv — description-group cluster labels for all rows.
- kmeans_profiles_k12.csv — full-data k=12 cluster sizes, skill summaries, family
  counts, and five representative postings per cluster.
- kmeans_assignments_k12.csv — description-group cluster labels for all rows at k=12.
- cluster_keyword_family_crosstab_k12.csv — one table with keyword and job-family
  breakdowns in side-by-side columns for each k=12 cluster. Entries are ranked by
  their counts independently within each cluster; side-by-side rows are not a
  keyword-to-family pairing. A description group can have multiple keywords, so
  keyword shares can add up to more than 100%.
- search_keywords in assignment files — original collection keywords linked through
  listing job IDs. They are provenance only and are not used to form clusters.
- kmeans_boundary_review_k12.csv — the 10% of postings whose skills are nearly as
  close to a second cluster as to their assigned cluster; review these as possible
  boundary cases, not automatic errors.
- kmeans_low_fit_review_k12.csv — the 5% of postings farthest from their assigned
  cluster center; these may be unusual, mixed, or poorly represented by any cluster.
- hierarchical_jaccard_sample_metrics.csv — sample silhouette and family alignment by k.
- hierarchical_jaccard_sample_profiles.csv — skill profiles in sample clusters.
- hierarchical_jaccard_sample_assignments_k8.csv — sample-level labels at k=8.

The full-matrix view uses every skill column in the current description-level
matrix. These outputs are an exploratory
answer to RQ3, not a final validated set of job profiles. Review cluster stability
and examples before naming profiles.
"""
    (OUTPUT_DIR / "README_RQ3.md").write_text(readme, encoding="utf-8")
    print(f"Outputs written under: {OUTPUT_DIR}")
    print("Existing matrix and dictionary files were read only.")


def jaccard_silhouette(binary: np.ndarray, labels: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    size = min(SILHOUETTE_SAMPLE, len(binary))
    indices = np.sort(rng.choice(len(binary), size, replace=False))
    x = binary[indices].astype(np.uint8)
    y = labels[indices]
    masks = []
    counts = x.sum(axis=1).astype(int)
    for row in x:
        mask = 0
        for j in np.flatnonzero(row):
            mask |= 1 << int(j)
        masks.append(mask)
    distances = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(i + 1, size):
            common = (masks[i] & masks[j]).bit_count()
            union = counts[i] + counts[j] - common
            d = 1 - (common / union if union else 0)
            distances[i, j] = distances[j, i] = d
    unique = np.unique(y)
    values = []
    for i, label in enumerate(y):
        same = y == label
        own_count = int(same.sum())
        if own_count <= 1:
            continue
        a = float(distances[i, same].sum() / (own_count - 1))
        b = min(float(distances[i, y == other].mean()) for other in unique if other != label)
        values.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(values)) if values else 0.0


if __name__ == "__main__":
    main()
