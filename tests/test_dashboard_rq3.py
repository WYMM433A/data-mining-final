from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard


class DashboardPcaTests(unittest.TestCase):
    def test_new_results_match_both_saved_pca_runs(self):
        data = dashboard.build_new_rq3()
        self.assertEqual(set(data["metrics"]["method"]), {"PCA"})
        self.assertEqual(set(data["profiles"]["k"]), {15})
        for view in dashboard.RQ3_VIEWS:
            profiles = data["profiles"][data["profiles"].category_view.eq(view)]
            metric = data["metrics"].query("category_view == @view and k == 15").iloc[0]
            self.assertEqual(len(profiles), 15)
            self.assertEqual(profiles.rows.sum(), metric.rows)
            self.assertEqual(data["agreement_groups"], metric.rows)
            self.assertEqual(len(data["boundary"].query("category_view == @view")),
                             math.ceil(metric.rows * 0.1))

    def test_changed_assignments_do_not_reuse_interpreted_names(self):
        data = dashboard.build_new_rq3()
        row = data["profiles"].query("category_view == 'six_categories' and cluster == 0").iloc[0]
        self.assertEqual(dashboard._pca_cluster_name(row, True), dashboard.PCA_K15_NAMES["six_categories"][0])
        self.assertEqual(dashboard._pca_cluster_name(row, False), row.suggested_name.replace("_", " "))
        with patch.dict(dashboard.PCA_K15_ASSIGNMENT_HASHES, {"six_categories": "different"}):
            self.assertFalse(dashboard.build_new_rq3()["names_valid"]["six_categories"])

    def test_missing_new_profiles_is_reported(self):
        missing = dashboard.NEW_RQ3_DIR / "not_a_profile.csv"
        with patch.object(dashboard, "NEW_RQ3_PROFILES_PATH", missing):
            with self.assertRaisesRegex(FileNotFoundError, "13_rq3_clustering_pilot_method2"):
                dashboard.build_new_rq3()

    def test_page_renders_both_views(self):
        app = AppTest.from_file(str(Path(dashboard.__file__)), default_timeout=90)
        data = dashboard.build_new_rq3()
        app.session_state["page"] = "RQ2 \u00b7 Skill clusters"
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        metric = data["metrics"].query("category_view == 'six_categories' and k == 15").iloc[0]
        self.assertEqual(app.metric[0].value, f"{metric.silhouette_tfidf:.3f}")
        row = data["profiles"].query("category_view == 'six_categories' and cluster == 0").iloc[0]
        name = dashboard._pca_cluster_name(row, data["names_valid"]["six_categories"])
        self.assertTrue(any(name in item.value for item in app.markdown))
        app.radio(key="new_rq3_view").set_value("four_categories").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        row = data["profiles"].query("category_view == 'four_categories' and cluster == 0").iloc[0]
        name = dashboard._pca_cluster_name(row, data["names_valid"]["four_categories"])
        self.assertTrue(any(name in item.value for item in app.markdown))


if __name__ == "__main__":
    unittest.main()
