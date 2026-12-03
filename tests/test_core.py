import math
import unittest

from tiny_li_chao_tree import LiChaoTree


class LiChaoTreeTests(unittest.TestCase):
    def test_empty_tree_returns_negative_infinity(self):
        tree = LiChaoTree(0.0, 10.0)
        self.assertEqual(tree.query(5.0), float("-inf"))

    def test_single_line(self):
        tree = LiChaoTree(0.0, 10.0)
        tree.add_line(2.0, 1.0)
        self.assertAlmostEqual(tree.query(0.0), 1.0)
        self.assertAlmostEqual(tree.query(5.0), 11.0)
        self.assertAlmostEqual(tree.query(10.0), 21.0)

    def test_two_lines_maximum(self):
        tree = LiChaoTree(0.0, 10.0)
        tree.add_line(1.0, 0.0)   # y = x
        tree.add_line(-1.0, 10.0) # y = 10 - x
        self.assertAlmostEqual(tree.query(0.0), 10.0)
        self.assertAlmostEqual(tree.query(5.0), 5.0)
        self.assertAlmostEqual(tree.query(10.0), 10.0)

    def test_many_lines(self):
        tree = LiChaoTree(0.0, 100.0, samples=256)
        lines = [
            (1.0, 0.0),
            (0.5, 20.0),
            (-2.0, 150.0),
            (3.0, -50.0),
            (0.0, 42.0),
        ]
        for m, b in lines:
            tree.add_line(m, b)

        for x in [0.0, 1.0, 25.0, 50.0, 75.0, 99.0, 100.0]:
            expected = max(m * x + b for m, b in lines)
            got = tree.query(x)
            self.assertAlmostEqual(got, expected, places=6)

    def test_query_outside_domain_is_clamped(self):
        tree = LiChaoTree(1.0, 3.0)
        tree.add_line(1.0, 0.0)  # y = x
        tree.add_line(-1.0, 4.0) # y = 4 - x
        self.assertAlmostEqual(tree.query(-10.0), tree.query(1.0))
        self.assertAlmostEqual(tree.query(100.0), tree.query(3.0))

    def test_duplicate_lines(self):
        tree = LiChaoTree(0.0, 10.0)
        tree.add_line(2.0, 3.0)
        tree.add_line(2.0, 3.0)
        self.assertAlmostEqual(tree.query(4.0), 11.0)

    def test_steep_and_flat_lines(self):
        tree = LiChaoTree(-5.0, 5.0, samples=128)
        tree.add_line(1e6, 0.0)
        tree.add_line(0.0, 1.0)
        self.assertAlmostEqual(tree.query(0.0), 1.0)
        self.assertAlmostEqual(tree.query(-1.0), 1.0)
        self.assertAlmostEqual(tree.query(1.0), 1e6)

    def test_invalid_interval_rejected(self):
        with self.assertRaises(ValueError):
            LiChaoTree(5.0, 5.0)
        with self.assertRaises(ValueError):
            LiChaoTree(10.0, 0.0)

    def test_invalid_samples_rejected(self):
        with self.assertRaises(ValueError):
            LiChaoTree(0.0, 1.0, samples=1)
        with self.assertRaises(ValueError):
            LiChaoTree(0.0, 1.0, samples=0)

    def test_fractional_domain(self):
        tree = LiChaoTree(0.5, 2.5, samples=32)
        tree.add_line(1.0, 0.0)
        tree.add_line(-1.0, 3.0)
        self.assertAlmostEqual(tree.query(0.5), 2.5)
        self.assertAlmostEqual(tree.query(1.5), 1.5)
        self.assertAlmostEqual(tree.query(2.5), 2.5)

    def test_line_crossing_domain_endpoints(self):
        tree = LiChaoTree(0.0, 10.0, samples=64)
        tree.add_line(1.0, 0.0)
        tree.add_line(1.0, 1.0)
        self.assertAlmostEqual(tree.query(5.0), 6.0)

    def test_many_insertions_still_correct(self):
        tree = LiChaoTree(-50.0, 50.0, samples=256)
        lines = []
        for i in range(40):
            m = (i - 20) * 0.25
            b = (i * 7) % 13 - 6
            lines.append((m, b))
            tree.add_line(m, b)
        for x in [-50.0, -20.0, 0.0, 13.0, 50.0]:
            expected = max(m * x + b for m, b in lines)
            got = tree.query(x)
            self.assertAlmostEqual(got, expected, places=6)


if __name__ == "__main__":
    unittest.main()
