"""Compare PCA and the pilot's SVD representation using the same K-means setup."""

from __future__ import annotations

import argparse
import importlib
from itertools import combinations
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

subspace = importlib.import_module("11_rq3_clustering_method2")
pilot = subspace.pilot
OUTPUT_DIR = pilot.ROOT / "outputs" / "11_rq3_pca_comparison"


def representations(binary: pd.DataFrame, dimensions: int, seed: int):
    """Return pilot-style TF-IDF and matched-dimensional PCA and SVD coordinates."""
    if binary.empty or binary.columns.has_duplicates:
        raise ValueError("The skill matrix must have rows and unique skill columns.")
    if binary.isna().any().any() or not binary.isin([0, 1]).all().all():
        raise ValueError("The skill matrix must contain only binary 0/1 values.")
    used = min(dimensions, len(binary) - 1, len(binary.columns))
    if used < 1:
        raise ValueError("At least two rows, one skill and one component are required.")
    tfidf = pilot.tfidf_matrix(binary.to_numpy(dtype=np.uint8))
    total_variance = float(np.var(tfidf, axis=0, ddof=1).sum())
    if total_variance <= 0:
        raise ValueError("PCA requires a skill matrix with nonzero TF-IDF variance.")
    pca = PCA(n_components=used, svd_solver="randomized", random_state=seed)
    pca_scores = pca.fit_transform(tfidf)
    svd_scores, _ = pilot.randomized_svd_scores(tfidf, used, seed)
    scores = {"PCA": pca_scores, "SVD": svd_scores}
    variance = {
        name: float(np.var(value, axis=0, ddof=1).sum() / total_variance)
        for name, value in scores.items()
    }
    return tfidf, scores, variance


def sampled_silhouette(data: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> float:
    sample_labels = labels[indices]
    unique_count = len(np.unique(sample_labels))
    if not 2 <= unique_count < len(indices):
        warnings.warn(
            "Silhouette is undefined for the sampled labels; recording NaN.",
            RuntimeWarning,
        )
        return float("nan")
    return float(silhouette_score(data[indices], sample_labels, metric="euclidean"))


def evaluate_coordinates(
    tfidf: np.ndarray,
    coordinates: np.ndarray,
    k: int,
    seeds: list[int],
    sample_indices: np.ndarray,
) -> tuple[dict, list[dict], np.ndarray]:
    """Compare single-start K-means runs; score the lowest-inertia run."""
    if len(seeds) < 2:
        raise ValueError("At least two seeds are needed to measure run stability.")
    if not 2 <= k < len(coordinates) or len(tfidf) != len(coordinates):
        raise ValueError("Require matching rows and 2 <= k < the number of rows.")
    if len(sample_indices) < 2 or np.any(sample_indices < 0) or np.any(sample_indices >= len(tfidf)):
        raise ValueError("Silhouette sample indices must identify at least two valid rows.")
    runs = []
    for seed in seeds:
        model = KMeans(
            n_clusters=k, n_init=1, max_iter=pilot.KMEANS_MAX_ITER,
            random_state=seed,
        )
        labels = model.fit_predict(coordinates)
        runs.append((seed, labels, float(model.inertia_)))
    best = min(runs, key=lambda run: run[2])
    pairs = [
        {
            "seed_1": left[0],
            "seed_2": right[0],
            "adjusted_rand_stability": float(adjusted_rand_score(left[1], right[1])),
        }
        for left, right in combinations(runs, 2)
    ]
    metrics = {
        "k": k,
        "best_seed": best[0],
        "best_inertia_in_reduced_space": best[2],
        "actual_clusters_best_run": len(np.unique(best[1])),
        "silhouette_sample_size": len(sample_indices),
        "silhouette_tfidf": sampled_silhouette(tfidf, best[1], sample_indices),
        "silhouette_reduced_space": sampled_silhouette(coordinates, best[1], sample_indices),
        "mean_pairwise_ari_stability": float(np.mean([pair["adjusted_rand_stability"] for pair in pairs])),
    }
    return metrics, pairs, best[1]


def plot_comparison(metrics: pd.DataFrame, view: str, output: Path) -> None:
    subset = metrics.loc[metrics.category_view.eq(view)].sort_values(["k", "method"])
    positions = np.arange(len(subset))
    silhouette = subset["silhouette_tfidf"].to_numpy()
    ari = subset["mean_pairwise_ari_stability"].to_numpy()
    labels = [f"{int(row.k)}\n{row.method}" for row in subset.itertuples()]

    fig, (stacked, separate) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    stacked.bar(positions, silhouette, label="Silhouette (common TF-IDF space)", color="#3478b8")
    # Opposite-sign scores start at zero rather than cancelling each other.
    bottom = np.where(np.sign(silhouette) == np.sign(ari), silhouette, 0)
    stacked.bar(positions, ari, bottom=bottom, label="Mean pairwise ARI stability", color="#e69f35")
    stacked.axhline(0, color="black", linewidth=0.8)
    stacked.set_ylabel("Stacked score")
    stacked.set_title("Stacked display (the sum of these different metrics has no interpretation)")
    stacked.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    stacked.margins(y=0.18)
    for i, (s, a) in enumerate(zip(silhouette, ari)):
        if np.isfinite(s) and np.isfinite(a):
            stacked.annotate(f"S {s:.3f}\nA {a:.3f}", (i, max(s, 0) + max(a, 0)),
                             ha="center", va="bottom", fontsize=7)
        else:
            stacked.annotate("undefined", (i, 0), rotation=90, ha="center", va="bottom", fontsize=7)

    separate.bar(positions - 0.2, silhouette, 0.4, color="#3478b8", label="Silhouette")
    separate.bar(positions + 0.2, ari, 0.4, color="#e69f35", label="ARI stability")
    separate.axhline(0, color="black", linewidth=0.8)
    separate.set_ylabel("Individual score")
    separate.set_xlabel("Number of clusters (k) and reduction method")
    separate.set_title("Same scores shown separately for direct comparison")
    separate.set_xticks(positions, labels)
    separate.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"PCA vs pilot-style SVD K-means: {view.replace('_', ' ')}")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    matrix, postings, views = subspace.load_inputs()
    metrics_rows, pair_rows, assignments = [], [], []

    with threadpool_limits(limits=1):
        for view, columns in views.items():
            tfidf, coordinates_by_method, variance = representations(
                matrix[columns], pilot.N_COMPONENTS, pilot.SEED
            )
            for k in pilot.K_VALUES:
                if k >= len(matrix):
                    raise ValueError(f"k={k} requires more than {k} postings.")
                sample_size = min(pilot.SILHOUETTE_SAMPLE, len(matrix))
                sample_indices = np.sort(
                    np.random.default_rng(pilot.SEED + k).choice(
                        len(matrix), size=sample_size, replace=False
                    )
                )
                seeds = [pilot.SEED + run * 97 + k for run in range(pilot.KMEANS_RUNS)]
                for method, coordinates in coordinates_by_method.items():
                    metrics, pairs, labels = evaluate_coordinates(
                        tfidf, coordinates, k, seeds, sample_indices
                    )
                    context = {
                        "category_view": view,
                        "method": method,
                        "description_groups": len(matrix),
                        "skill_columns": len(columns),
                        "components": coordinates.shape[1],
                        "variance_captured": variance[method],
                    }
                    metrics_rows.append({**context, **metrics})
                    pair_rows.extend(
                        {"category_view": view, "method": method, "k": k, **pair}
                        for pair in pairs
                    )
                    assignment = postings.copy()
                    assignment.insert(0, "category_view", view)
                    assignment.insert(1, "method", method)
                    assignment.insert(2, "k", k)
                    assignment["cluster"] = labels
                    assignments.append(assignment)
                    print(
                        f"{view} {method} k={k}: silhouette (TF-IDF)="
                        f"{metrics['silhouette_tfidf']:.3f}, "
                        f"ARI stability={metrics['mean_pairwise_ari_stability']:.3f}",
                        flush=True,
                    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metrics_rows)
    results.to_csv(args.output_dir / "comparison_metrics.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(args.output_dir / "pairwise_stability.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(args.output_dir / "assignments.csv", index=False)
    for view in views:
        plot_comparison(results, view, args.output_dir / f"comparison_{view}.png")
    print(f"Outputs written under: {args.output_dir}")


if __name__ == "__main__":
    main()
