import importlib
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
comparison = importlib.import_module("11_rq3_pca_comparison")


class PCAComparisonTests(unittest.TestCase):
    def test_pca_and_svd_adapt_to_skill_count(self):
        binary = pd.DataFrame(
            [[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]],
            columns=["a", "b", "new_skill"],
        )
        tfidf, scores, variance = comparison.representations(binary, 30, 42)
        self.assertEqual(tfidf.shape, (4, 3))
        self.assertEqual(scores["PCA"].shape, (4, 3))
        self.assertEqual(scores["SVD"].shape, (4, 3))
        np.testing.assert_allclose(scores["PCA"].mean(axis=0), 0, atol=1e-6)
        self.assertGreater(variance["PCA"], 0.99)

    def test_scores_use_best_run_and_pairwise_stability(self):
        data = np.array([
            [0.0, 0.0], [0.0, 0.1], [0.1, 0.0], [0.1, 0.1],
            [5.0, 5.0], [5.0, 5.1], [5.1, 5.0], [5.1, 5.1],
        ])
        seeds = [1, 2, 3]
        indices = np.arange(len(data))
        with threadpool_limits(limits=1):
            metrics, pairs, labels = comparison.evaluate_coordinates(data, data, 2, seeds, indices)
            runs = [
                KMeans(n_clusters=2, n_init=1, max_iter=comparison.pilot.KMEANS_MAX_ITER,
                       random_state=seed).fit(data)
                for seed in seeds
            ]
        best = min(runs, key=lambda model: model.inertia_)
        self.assertEqual(metrics["best_seed"], seeds[runs.index(best)])
        np.testing.assert_array_equal(labels, best.labels_)
        self.assertAlmostEqual(metrics["silhouette_tfidf"], silhouette_score(data, best.labels_))
        expected = np.mean([
            adjusted_rand_score(runs[i].labels_, runs[j].labels_)
            for i, j in [(0, 1), (0, 2), (1, 2)]
        ])
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(metrics["mean_pairwise_ari_stability"], expected)

    def test_undefined_silhouette_is_explicit(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = comparison.sampled_silhouette(
                np.zeros((3, 2)), np.zeros(3), np.arange(3)
            )
        self.assertTrue(np.isnan(value))
        self.assertIn("undefined", str(caught[0].message))

    def test_chart_handles_negative_scores(self):
        results = pd.DataFrame({
            "category_view": ["test", "test"],
            "method": ["PCA", "SVD"],
            "k": [2, 2],
            "silhouette_tfidf": [-0.2, 0.1],
            "mean_pairwise_ari_stability": [0.5, -0.1],
        })
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "comparison.png"
            comparison.plot_comparison(results, "test", image)
            self.assertGreater(image.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
