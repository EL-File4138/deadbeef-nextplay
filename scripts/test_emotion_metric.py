import sqlite3
import unittest
from contextlib import closing

import pilot_features as pf

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "requires Phase 2 numpy environment")
class EmotionMetricTests(unittest.TestCase):
    def test_pool_sensitivity_conditions_on_eligible_neighbors(self):
        from train_population_head import pool_sensitivity

        pred = np.zeros((3, 10))
        pred[:, 8] = [0, 1, 3]
        errors = pool_sensitivity(pred, np.array(["a", "a", "b"]), pred[:, 8:])
        # Only the last anchor has two eligible choices: distances 2, 3.
        self.assertAlmostEqual(errors[0], 7 / 3)
        self.assertAlmostEqual(errors[1], (3 + 2 + (2 * 2 + 3) / 3) / 3)

    def test_band_rhythm_periodic_and_silent_frames(self):
        from train_population_head import band_rhythm

        mel = np.zeros((400, 40))
        np.testing.assert_array_equal(band_rhythm(mel), np.zeros(18))
        mel[1::40] = 1
        stats = band_rhythm(mel)
        np.testing.assert_allclose(stats[:6], 1)
        self.assertTrue((stats[6:10] > 0.89).all())
        np.testing.assert_allclose(stats[14:], 10 / 399)

    def test_seed_stability_excludes_same_artist_neighbors(self):
        from train_population_head import cross_artist_nearest

        pred = np.zeros((4, 10))
        pred[:, 8] = [0, 0.01, 0.3, 0.31]
        np.testing.assert_array_equal(
            cross_artist_nearest(pred, np.array(["a", "a", "b", "b"])), [2, 2, 1, 1]
        )
        with self.assertRaisesRegex(ValueError, "cross-artist"):
            cross_artist_nearest(pred, np.array(["a"] * 4))

    def test_teacher_requires_exact_body_windows(self):
        from train_population_head import verify_windows

        with (
            closing(sqlite3.connect(":memory:")) as catalog,
            closing(sqlite3.connect(":memory:")) as teacher,
        ):
            catalog.execute(
                "CREATE TABLE track_summaries(track_path,role,start_seconds,duration_seconds)"
            )
            catalog.execute("INSERT INTO track_summaries VALUES ('song','body',15,30)")
            teacher.execute(
                "CREATE TABLE embeddings(track_path,window_start_seconds,window_duration_seconds)"
            )
            teacher.execute("INSERT INTO embeddings VALUES ('song',0,30)")
            with self.assertRaisesRegex(ValueError, "body"):
                verify_windows(catalog, teacher)
            teacher.execute("UPDATE embeddings SET window_start_seconds=15")
            verify_windows(catalog, teacher)
            catalog.execute(
                "INSERT INTO track_summaries VALUES ('short','body',0,4.788)"
            )
            with self.assertRaisesRegex(ValueError, "body"):
                verify_windows(catalog, teacher)
            verify_windows(catalog, teacher, minimum_duration=10)
            teacher.execute("INSERT INTO embeddings VALUES ('song',0,30)")
            with self.assertRaisesRegex(ValueError, "body"):
                verify_windows(catalog, teacher, minimum_duration=10)

    def test_population_gate_requires_strict_improvement_over_both_arms(self):
        from evaluate_emotion_metric import population_metrics

        x = np.arange(12, dtype=float)[:, None]
        labels = np.column_stack((x[:, 0] / 12, np.zeros(12)))
        arms = {"equal_weights": x, "teacher_weights": x, "rust_population_head": x}
        result = population_metrics(arms, labels, [str(i // 2) for i in range(12)])
        self.assertEqual(result["pairs"], 60)
        self.assertFalse(result["passed"])
        head = result["arms"]["rust_population_head"]
        self.assertAlmostEqual(head["nearest_emotion_distance"], 14 / 144)
        expected = np.mean(
            [abs(i - j) / 12 for i in range(12) for j in range(12) if i // 2 != j // 2]
        )
        self.assertAlmostEqual(head["top10_mean_emotion_distance"], expected)
        self.assertLess(head["top5_mean_emotion_distance"], expected)
        self.assertGreater(head["cross_artist_pair_spearman"], 0.98)
        for intervals in result["artist_jackknife_95_intervals"].values():
            self.assertEqual(intervals["nearest_reduction"], [0, 0])
            self.assertEqual(intervals["top5_reduction"], [0, 0])
            self.assertEqual(intervals["top10_reduction"], [0, 0])
            self.assertEqual(intervals["spearman_increase"], [0, 0])
        self.assertNotIn("nearest_reduction", result["required"])
        self.assertFalse(result["complete_neighborhoods"])

    def test_metrics_without_private_baseline_do_not_claim_qualification(self):
        from evaluate_emotion_metric import artist_identity, population_metrics

        self.assertEqual(artist_identity(" Lady  GaGa "), artist_identity("Lady Gaga"))
        x = np.arange(12, dtype=float)[:, None]
        report = population_metrics({"rust_population_head": x}, x, list(range(12)))
        self.assertIsNone(report["passed"])
        self.assertTrue(report["complete_neighborhoods"])
        self.assertEqual(report["artist_jackknife_95_intervals"], {})


class SpearmanTests(unittest.TestCase):
    def test_spearman_handles_ties_and_constants(self):
        # Exact hand-computed values, including average-rank ties.
        self.assertAlmostEqual(pf.spearman([1, 2, 3, 4], [1, 3, 2, 4]), 0.8)
        self.assertAlmostEqual(pf.spearman([1, 2, 2, 3], [1, 2, 3, 3]), 3.75 / 4.5)
        self.assertAlmostEqual(pf.spearman([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(pf.spearman([1, 2, 3], [3, 2, 1]), -1.0)
        # A constant side has no defined rank correlation and must never prune.
        self.assertIsNone(pf.spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(pf.spearman([1, 2, 3], [2, 2, 2]))
        self.assertIsNone(pf.spearman([1, 2], [1, 2]))

    def test_rankdata_uses_average_ties(self):
        self.assertEqual(pf._rankdata([1, 2, 2, 3]), [1, 2.5, 2.5, 4])
        self.assertEqual(pf._rankdata([5, 5, 5]), [2, 2, 2])


if __name__ == "__main__":
    unittest.main()
