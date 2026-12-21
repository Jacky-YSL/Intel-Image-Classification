import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.mine_hard_samples import reason, reviewed, save_csv, splits


class HardExamples(unittest.TestCase):
    def test_split(self):
        ids = np.random.default_rng(42).permutation(14034)
        folds = splits(ids[:11227], ids[11227:], np.arange(14034) % 6, 42)
        self.assertEqual([len(b) for _, b in folds], [3743, 3742, 3742])
        for a, b in folds:
            self.assertEqual(set(a) | set(b), set(ids[:11227]))
            self.assertFalse(set(a) & set(b))
        with self.assertRaises(ValueError):
            splits(ids[:11227], ids[11226:], np.arange(14034) % 6, 42)

    def test_selection(self):
        self.assertTrue(reason("glacier", "glacier", "mountain", .02))
        self.assertTrue(reason("street", "buildings", "sea", .99))
        self.assertFalse(reason("forest", "sea", "street", .01))
        self.assertFalse(reason("mountain", "mountain", "glacier", .2))

    def test_review(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(path=p, true="street", reason="pair_error") for p in "ab"]
            save_csv(root / "oof.csv", rows)
            save_csv(root / "review.csv", [dict(**rows[0], decision="approve")])
            self.assertEqual(reviewed(root, ["b", "a"], 2), [1, 2])
            with self.assertRaises(ValueError):
                reviewed(root, ["b", "c"], 2)


if __name__ == "__main__":
    unittest.main()
