"""The scoring tools on small hand-made inputs."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from evaluate_commute import accuracy, extended_metrics, perplexity_matrices, read_scores  # noqa: E402
from make_image_order import derangement  # noqa: E402
from score_translations import parse_bleu, sort_hypotheses  # noqa: E402
from summarize_test import count_matches  # noqa: E402


class TestCommute(unittest.TestCase):
    def test_item_order_to_matrix(self):
        # scores are log2-probabilities, so PPL = 2 ** -score
        # item 0 shows I1 (correct T1, incorrect T2), item 1 shows I2 (correct T2, incorrect T1)
        correct = [-math.log2(11), -math.log2(22)]
        incorrect = [-math.log2(12), -math.log2(21)]
        ((p11, p12, p21, p22),) = perplexity_matrices(correct, incorrect)
        for value, expected in zip((p11, p12, p21, p22), (11, 12, 21, 22)):
            self.assertAlmostEqual(value, expected)

    def check(self, matrix, tc, ic, gtc, gic):
        self.assertEqual(
            extended_metrics([matrix]), {"TC": tc, "IC": ic, "GTC": gtc, "GIC": gic}
        )

    def test_all_right(self):
        self.check((1, 2, 2, 1), 100, 100, 100, 100)

    def test_all_wrong(self):
        self.check((2, 1, 1, 2), 0, 0, 0, 0)

    def test_image_is_ignored(self):
        # T1 always preferred: one of two TC comparisons is right, and IC sees only ties
        self.check((1, 2, 1, 2), 50, 0, 0, 0)

    def test_right_images_but_text_bias(self):
        # T1 is cheaper under both images, but each T is cheaper with its own image
        self.check((1, 4, 2, 3), 50, 100, 0, 100)

    def test_right_texts_but_image_bias(self):
        # I1 makes everything cheaper, but each image prefers its own translation
        self.check((1, 2, 4, 3), 100, 50, 100, 0)

    def test_denominators(self):
        metrics = extended_metrics([(1, 2, 2, 1), (1, 4, 2, 3)])
        self.assertEqual(metrics, {"TC": 75, "IC": 100, "GTC": 50, "GIC": 100})

    def test_accuracy_counts_ties_as_errors_and_equals_tc(self):
        correct, incorrect = [-1.0, -2.0, -3.0, -1.0], [-2.0, -2.0, -1.0, -4.0]
        self.assertEqual(accuracy(correct, incorrect), 50)
        matrices = perplexity_matrices(correct, incorrect)
        self.assertEqual(extended_metrics(matrices)["TC"], 50)

    def test_read_scores(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "correct.log"
            log.write_text("S-1\tx\nH-1\t-2.5\ty\nP-1\t-1 -4\nH-0\t-0.5\tz\n")
            self.assertEqual(read_scores(log), [-0.5, -2.5])
            log.write_text("H-1\t-2.5\ty\n")
            with self.assertRaises(ValueError):
                read_scores(log)


class TestMaskedWords(unittest.TestCase):
    def test_rules(self):
        cases = [
            ("ein rotes auto", "rotes", (1, 1)),
            ("ein rote auto", "rotes", (0, 1)),
            ("ein rote auto", "rotes/rote/rot/", (1, 1)),  # relaxed list
            ("ein rot-blaues auto", "rot blaues", (2, 2)),  # split at hyphens
            ("ein mann", "mann mann", (1, 2)),  # a word matches only once
            ("ein mann", "-1", (0, 0)),
            ("ein mann", "-", (1, 1)),
        ]
        for hypothesis, answer, expected in cases:
            self.assertEqual(count_matches([hypothesis], [answer]), expected, answer)


class TestOther(unittest.TestCase):
    def test_image_order(self):
        order = derangement(461, 1).tolist()
        self.assertEqual(sorted(order), list(range(461)))
        self.assertFalse([i for i, j in enumerate(order) if i == j])
        self.assertEqual(order, derangement(461, 1).tolist())

    def test_hypotheses(self):
        self.assertEqual(sort_hypotheses(["1\tb\n", "0\ta c \n"]), ["a c", "b"])
        with self.assertRaises(ValueError):
            sort_hypotheses(["1\tb\n"])

    def test_bleu_line(self):
        line = "Generate test with beam=5: BLEU4 = 42.07, 71.6/48.0/34.8/25.3 (BP=1.0)\n"
        self.assertEqual(parse_bleu("noise\n" + line), 42.07)
        with self.assertRaises(ValueError):
            parse_bleu("crashed")


if __name__ == "__main__":
    unittest.main()
