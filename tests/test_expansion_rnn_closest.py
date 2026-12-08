import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import expansion_rnn_closest


class TestExpansionRNNClosest(unittest.TestCase):
    @staticmethod
    def _toy_six_points():
        """6-point configuration from Section II.D / Fig. 5 (A, B, C, D, E, F).

        1-NNG edges:
          A(0) <-> B(1), C(2) -> B(1)
          D(3) <-> E(4), F(5) -> E(4)
        """
        return np.array([
            [0.0, 0.0],   # 0: A
            [1.0, 1.0],   # 1: B
            [-0.5, 2.5],  # 2: C
            [5.0, 0.0],   # 3: D
            [5.5, 1.0],   # 4: E
            [5.0, 2.5],   # 5: F
        ])

    def test_toy_illustration_case_1_seeds_A_then_E(self):
        """Reproduce Section II.D Case 1 (Figs. 6-7): seeds A then E -> {A,B,C}, {D,E,F}."""
        X = self._toy_six_points()
        # Unassigned starts as [0, 1, 2, 3, 4, 5].
        # Pick index 0 -> A(0), which expands to B(1), C(2); remaining unassigned = [5, 4, 3].
        # Pick index 1 -> E(4), which expands to D(3), F(5).
        with patch("numpy.random.randint", side_effect=[0, 1]):
            labels, runtime = expansion_rnn_closest.expansion_rnn_plus_closest_clustering(X)

        self.assertGreaterEqual(runtime, 0.0)
        np.testing.assert_array_equal(labels, np.array([0, 0, 0, 1, 1, 1]))

        metrics = expansion_rnn_closest.calculate_cluster_metrics(labels)
        self.assertEqual(metrics["num_clusters"], 2)
        self.assertEqual(metrics["num_outliers"], 0)
        self.assertEqual(metrics["min_cluster_size"], 3)
        self.assertEqual(metrics["max_cluster_size"], 3)
        self.assertAlmostEqual(metrics["avg_cluster_size"], 3.0)

    def test_toy_illustration_case_2_seeds_F_C_A_D(self):
        """Reproduce Section II.D Case 2 (Figs. 8-9): seeds F, C, A, D -> {E,F}, {B,C}, outliers A, D."""
        X = self._toy_six_points()
        # Seed F(5) -> aug E(4); Seed C(2) -> aug B(1); Seed A(0) -> outlier; Seed D(3) -> outlier.
        with patch("numpy.random.randint", side_effect=[5, 2, 0, 0]):
            labels, _ = expansion_rnn_closest.expansion_rnn_plus_closest_clustering(X)

        self.assertEqual(labels[4], labels[5])  # {E, F}
        self.assertEqual(labels[1], labels[2])  # {B, C}
        self.assertNotEqual(labels[4], labels[1])
        self.assertEqual(labels[0], -1)         # A is singleton outlier
        self.assertEqual(labels[3], -1)         # D is singleton outlier

        metrics = expansion_rnn_closest.calculate_cluster_metrics(labels)
        self.assertEqual(metrics["num_clusters"], 2)
        self.assertEqual(metrics["num_outliers"], 2)
        self.assertEqual(metrics["min_cluster_size"], 2)
        self.assertEqual(metrics["max_cluster_size"], 2)
        self.assertAlmostEqual(metrics["avg_cluster_size"], 2.0)

    def test_augmentation_does_not_expand_reverse_neighbors_fig2(self):
        """Verify Fig. 2 invariant: NN(seed) added via augmentation is NOT expanded."""
        # A(0) -> B(1) -> C(2) <-> D(3)
        # Distances: d(A,B)=1.5, d(B,C)=1.2, d(C,D)=1.0, d(A,C)=2.7, d(B,D)=2.2
        X = np.array([
            [0.0, 0.0],  # 0: A
            [1.5, 0.0],  # 1: B
            [2.7, 0.0],  # 2: C
            [3.7, 0.0],  # 3: D
        ])
        # Seed B(1): RNN expands to A(0); aug adds NN(B)=C(2) without exploring R(C)={D(3)}.
        # Remaining D(3) has R(D)={C(2)} (assigned) and NN(D)=C(2) (assigned) -> outlier -1.
        with patch("numpy.random.randint", side_effect=[1, 0]):
            labels, _ = expansion_rnn_closest.expansion_rnn_plus_closest_clustering(X)

        np.testing.assert_array_equal(labels, np.array([0, 0, 0, -1]))

    def test_metrics_all_outliers_fallback(self):
        labels = np.array([-1, -1, -1])
        metrics = expansion_rnn_closest.calculate_cluster_metrics(labels)
        self.assertEqual(
            metrics,
            {
                "min_cluster_size": 0,
                "max_cluster_size": 0,
                "avg_cluster_size": 0.0,
                "num_clusters": 0,
                "num_outliers": 3,
            },
        )

    def test_default_point_counts_no_duplicates_and_bounds(self):
        counts = expansion_rnn_closest.default_point_counts()
        self.assertEqual(len(counts), 37)
        self.assertEqual(len(counts), len(set(counts)))
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(counts[0], 1_000)
        self.assertEqual(counts[9], 10_000)
        self.assertEqual(counts[10], 20_000)
        self.assertEqual(counts[-1], 10_000_000)

    def test_generators_shapes_and_ranges(self):
        np.random.seed(42)
        Xu = expansion_rnn_closest.generate_uniform_nd(500, 3)
        self.assertEqual(Xu.shape, (500, 3))
        self.assertTrue(np.all((Xu >= 1.0) & (Xu <= 100.0)))

        Xg = expansion_rnn_closest.generate_gaussian_nd(500, 2)
        self.assertEqual(Xg.shape, (500, 2))

    def test_runner_outputs_distinct_files_and_table1_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for dist in ("uniform", "gaussian"):
                out_dir = os.path.join(tmpdir, f"results_{dist}_2d")
                summary = expansion_rnn_closest.run_experiments(
                    distribution=dist,
                    dimension=2,
                    trials=3,
                    point_counts=[50, 100],
                    output_dir=out_dir,
                )

                for n in (50, 100):
                    trial_csv = os.path.join(out_dir, f"{dist}_2d_{n}.csv")
                    self.assertTrue(os.path.exists(trial_csv))
                    df = pd.read_csv(trial_csv)
                    self.assertEqual(len(df), 3)
                    self.assertTrue((df["dataset_name"] == f"{dist}_2d_{n}").all())
                    self.assertTrue((df["distribution"] == dist).all())
                    self.assertTrue(
                        (df["total_clusters"] == df["num_clusters"] + df["num_outliers"]).all()
                    )

                summary_csv = os.path.join(out_dir, f"{dist}_2d_summary.csv")
                self.assertTrue(os.path.exists(summary_csv))
                self.assertIn(("max_cluster_size", "max"), summary.columns)
                self.assertIn(("total_clusters", "mean"), summary.columns)
                self.assertIn(("outlier_pct", "mean"), summary.columns)

    def test_single_point_is_one_outlier(self):
        labels, runtime = expansion_rnn_closest.expansion_rnn_plus_closest_clustering(
            np.array([[1.0, 2.0]])
        )

        self.assertGreaterEqual(runtime, 0.0)
        np.testing.assert_array_equal(labels, np.array([-1]))
        self.assertEqual(
            expansion_rnn_closest.calculate_cluster_metrics(labels),
            {
                "min_cluster_size": 0,
                "max_cluster_size": 0,
                "avg_cluster_size": 0.0,
                "num_clusters": 0,
                "num_outliers": 1,
            },
        )

    def test_clustering_rejects_invalid_point_arrays(self):
        invalid_inputs = (
            np.empty((0, 2)),
            np.empty((2, 0)),
            np.array([1.0, 2.0]),
            np.array([[1.0, np.nan]]),
            np.array([[np.inf, 2.0]]),
        )

        for X in invalid_inputs:
            with self.subTest(shape=X.shape):
                with self.assertRaises(ValueError):
                    expansion_rnn_closest.expansion_rnn_plus_closest_clustering(X)

    def test_metrics_mixed_labels_ignore_outliers(self):
        labels = np.array([0, 0, 1, 1, 1, -1, -1])
        metrics = expansion_rnn_closest.calculate_cluster_metrics(labels)

        self.assertEqual(
            metrics,
            {
                "min_cluster_size": 2,
                "max_cluster_size": 3,
                "avg_cluster_size": 2.5,
                "num_clusters": 2,
                "num_outliers": 2,
            },
        )

    def test_generators_validate_requested_dimensions(self):
        with self.assertRaisesRegex(ValueError, "Unsupported distribution"):
            expansion_rnn_closest.run_experiments(distribution="cauchy", trials=1)
        with self.assertRaisesRegex(ValueError, "dimension must be >= 1"):
            expansion_rnn_closest.run_experiments(dimension=0, trials=1)
        with self.assertRaisesRegex(ValueError, "trials must be >= 1"):
            expansion_rnn_closest.run_experiments(trials=0)

    def test_runner_rejects_empty_and_invalid_point_counts(self):
        with self.assertRaisesRegex(ValueError, "at least one sample size"):
            expansion_rnn_closest.run_experiments(point_counts=[], trials=1)
        with self.assertRaisesRegex(ValueError, "values must be >= 1"):
            expansion_rnn_closest.run_experiments(point_counts=[0], trials=1)
        with self.assertRaisesRegex(ValueError, "values must be integers"):
            expansion_rnn_closest.run_experiments(point_counts=[10.5], trials=1)

    def test_parse_args_returns_custom_settings(self):
        args = expansion_rnn_closest.parse_args([
            "--distribution", "gaussian",
            "--dimension", "3",
            "--trials", "7",
            "--point-counts", "100", "500",
            "--output-dir", "custom_results",
            "--all-settings",
        ])

        self.assertEqual(args.distribution, "gaussian")
        self.assertEqual(args.dimension, 3)
        self.assertEqual(args.trials, 7)
        self.assertEqual(args.point_counts, [100, 500])
        self.assertEqual(args.output_dir, "custom_results")
        self.assertTrue(args.all_settings)

    def test_main_all_settings_runs_four_experiments(self):
        args = expansion_rnn_closest.parse_args([
            "--all-settings",
            "--trials", "2",
            "--point-counts", "25",
        ])
        calls = []

        def record_run(**kwargs):
            calls.append(kwargs)

        with patch.object(expansion_rnn_closest, "parse_args", return_value=args), \
             patch.object(expansion_rnn_closest, "run_experiments", side_effect=record_run):
            expansion_rnn_closest.main([])

        self.assertEqual(len(calls), 4)
        self.assertEqual(
            {(call["distribution"], call["dimension"]) for call in calls},
            {("uniform", 2), ("uniform", 3), ("gaussian", 2), ("gaussian", 3)},
        )
        self.assertTrue(all(call["trials"] == 2 for call in calls))
        self.assertTrue(all(call["point_counts"] == [25] for call in calls))

    def test_uniform_wrapper_preserves_dimension(self):
        with patch.object(expansion_rnn_closest, "run_experiments") as runner:
            expansion_rnn_closest.run_uniform_nd_experiments(3)

        runner.assert_called_once_with(distribution="uniform", dimension=3)

    def test_frontend_demo_assets_exist(self):
        frontend_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "frontend",
        )
        html_path = os.path.join(frontend_dir, "index.html")
        css_path = os.path.join(frontend_dir, "styles.css")
        js_path = os.path.join(frontend_dir, "app.js")

        self.assertTrue(os.path.isfile(html_path))
        self.assertTrue(os.path.isfile(css_path))
        self.assertTrue(os.path.isfile(js_path))

        with open(html_path, "r", encoding="utf-8") as html_file:
            html = html_file.read()
        with open(js_path, "r", encoding="utf-8") as js_file:
            javascript = js_file.read()

        self.assertIn('id="graph"', html)
        self.assertIn('id="step"', html)
        self.assertIn("case1", javascript)
        self.assertIn("case2", javascript)
        self.assertIn("fig2", javascript)


if __name__ == "__main__":
    unittest.main()
