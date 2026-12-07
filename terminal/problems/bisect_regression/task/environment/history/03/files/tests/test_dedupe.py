import unittest

from textkit.dedupe import dedupe


class DedupeTest(unittest.TestCase):
    def test_keeps_first(self):
        self.assertEqual(dedupe(["a", "b", "A ", "c", "b"]), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
