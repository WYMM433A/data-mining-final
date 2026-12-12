import importlib
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
subspace = importlib.import_module("11_rq3_clustering_method2")


class SubspaceClusteringTests(unittest.TestCase):
    def setUp(self):
        self.binary = pd.DataFrame(
            [
                [1, 1, 1, 0],
                [1, 1, 1, 0],
                [1, 1, 0, 1],
                [1, 1, 0, 1],
                [1, 1, 1, 1],
                [1, 1, 0, 0],
                [0, 0, 0, 0],
            ],
            columns=["A", "B", "C", "D"],
        )
        self.postings = pd.DataFrame({
            "description_group_id": [str(i) for i in range(7)],
            "job_family_for_interpretation": ["family"] * 7,
            "title_for_interpretation": ["title"] * 7,
        })

    def test_overlapping_memberships_and_unmatched_rows(self):
        profiles, memberships, coverage, summary = subspace.build_view_results(
            "test", self.binary, self.postings, 0.3, 2, 3
        )
        self.assertEqual(profiles["subspace_skills"].tolist(), ["A; B; C", "A; B; D"])
        self.assertEqual(profiles["description_groups"].tolist(), [3, 3])
        self.assertEqual(len(memberships), 6)
        self.assertEqual(coverage["cluster_memberships"].tolist(), [1, 1, 1, 1, 2, 0, 0])
        self.assertEqual(summary["groups_in_multiple_clusters"], 1)
        self.assertEqual(summary["groups_with_no_skills_in_view"], 1)
        self.assertEqual(summary["groups_unmatched"], 2)

    def test_maximality_is_limited_by_max_skills(self):
        subspaces = subspace.maximal_subspaces(self.binary, 0.14, 2, 4)
        self.assertEqual([skills for skills, _ in subspaces], [("A", "B", "C", "D")])

    def test_new_skill_column_is_discovered(self):
        binary = self.binary.assign(NewSkill=[1, 1, 1, 0, 0, 0, 0])
        subspaces = subspace.maximal_subspaces(binary, 0.3, 2, 3)
        self.assertIn(("A", "B", "NewSkill"), [skills for skills, _ in subspaces])

    def test_no_clusters_returns_coverage(self):
        profiles, memberships, coverage, summary = subspace.build_view_results(
            "test", self.binary, self.postings, 1.0, 2, 3
        )
        self.assertTrue(profiles.empty)
        self.assertTrue(memberships.empty)
        self.assertEqual(len(coverage), 7)
        self.assertEqual(summary["groups_unmatched"], 7)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            subspace.maximal_subspaces(self.binary.assign(A=2), 0.3, 2, 3)
        with self.assertRaisesRegex(ValueError, "min_support"):
            subspace.maximal_subspaces(self.binary, 0, 2, 3)
        with self.assertRaisesRegex(ValueError, "min_skills"):
            subspace.maximal_subspaces(self.binary, 0.3, 4, 3)


if __name__ == "__main__":
    unittest.main()
