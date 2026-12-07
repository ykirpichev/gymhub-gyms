import unittest

from batcher import run_batched


def echo_model(rows):
    return [[tok * 10 for tok in row] for row in rows]


class BatchingTest(unittest.TestCase):
    def test_single_batch(self):
        self.assertEqual(run_batched([[1, 2], [3, 4]], echo_model, 4, 64), [[10, 20], [30, 40]])

    def test_full_batches(self):
        reqs = [[1], [2], [3], [4]]
        self.assertEqual(run_batched(reqs, echo_model, 2, 64), [[10], [20], [30], [40]])

    def test_too_long(self):
        with self.assertRaises(ValueError):
            run_batched([[1] * 9], echo_model, 4, 8)


if __name__ == "__main__":
    unittest.main()
