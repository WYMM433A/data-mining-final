import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
analysis = importlib.import_module("13_rq3_clustering_pilot_method2")


class NewDataClusteringTests(unittest.TestCase):
    def test_selects_silhouette_winner_per_level_and_view(self):
        metrics = pd.DataFrame([
            ["description", "six", "PCA", 5, 5, 0.3, 0.9],
            ["description", "six", "SVD", 8, 8, 0.4, 0.2],
            ["description", "six", "PCA", 10, 10, 0.4, 0.7],
            ["listing", "six", "SVD", 5, 5, 0.5, 0.4],
            ["listing", "six", "PCA", 8, 7, 0.9, 0.9],
        ], columns=["data_level", "category_view", "method", "k",
                    "actual_clusters_best_run", "silhouette_tfidf", "mean_pairwise_ari_stability"])
        winners = analysis.best_runs(metrics).set_index("data_level")
        self.assertEqual((winners.loc["description", "method"], winners.loc["description", "k"]),
                         ("PCA", 10))
        self.assertEqual((winners.loc["listing", "method"], winners.loc["listing", "k"]),
                         ("SVD", 5))

    def test_profiles_count_rows_and_derive_distinctive_names(self):
        binary = pd.DataFrame({"A": [1, 1, 0, 0], "B": [0, 0, 1, 1]})
        profiles = analysis.cluster_profiles(
            binary, pd.Series(["x", "x", "y", "y"]), np.array([0, 0, 1, 1])
        ).set_index("cluster")
        self.assertEqual(profiles.loc[0, "suggested_name"], "A")
        self.assertEqual(profiles.loc[1, "suggested_name"], "B")
        self.assertEqual(profiles.rows.tolist(), [2, 2])
        self.assertEqual(profiles.loc[1, "largest_job_family"], "y")

    def test_pca_reviews_rank_boundary_and_low_fit_rows(self):
        matrix = pd.DataFrame({
            "job_id": [str(i) for i in range(20)],
            "description_group_id": [str(i) for i in range(20)],
            "job_family": ["x"] * 20,
        })
        binary = pd.DataFrame({"A": [1] * 10 + [0] * 10, "B": [0] * 10 + [1] * 10})
        coordinates = np.r_[np.arange(10), np.arange(100, 110)].reshape(-1, 1)
        labels = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
        boundary, low_fit = analysis.pca_review_rows(matrix, binary, coordinates, labels)
        self.assertEqual(len(boundary), 2)
        self.assertEqual(len(low_fit), 1)
        self.assertEqual(set(boundary.job_id), {"9", "10"})
        self.assertEqual(low_fit.iloc[0].job_id, "0")
        self.assertTrue((boundary.assigned_cluster != boundary.closest_alternative_cluster).all())

    def test_new_dictionary_mapping_and_listing_group_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            pd.DataFrame({
                "canonical_skill": ["Python", "Skill New"],
                "category": ["Programming Languages", "Technical Concepts"],
            }).to_csv(path / "final_skill_dictionary.csv", index=False)
            desc = pd.DataFrame({
                "job_id": ["1", "2"], "description_group_id": ["1", "2"],
                "job_family": ["x", "y"], "Python": [1, 0], "Skill_New": [0, 1],
            })
            listing = pd.concat([desc, desc.iloc[[0]].assign(job_id="3")], ignore_index=True)
            desc.to_csv(path / "job_skill_matrix_description_level.csv", index=False)
            listing.to_csv(path / "job_skill_matrix_listing_level.csv", index=False)
            matrices, views = analysis.load_new_inputs(path)
            self.assertEqual(views["four_categories"], ["Python"])
            self.assertEqual(views["six_categories"], ["Python", "Skill_New"])
            self.assertEqual(len(matrices["listing"]), 3)
            listing.rename(columns={"Skill_New": "Missing"}).to_csv(
                path / "job_skill_matrix_listing_level.csv", index=False
            )
            with self.assertRaisesRegex(ValueError, "missing from dictionary"):
                analysis.load_new_inputs(path)


if __name__ == "__main__":
    unittest.main()
