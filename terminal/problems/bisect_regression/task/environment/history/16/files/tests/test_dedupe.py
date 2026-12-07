import unittest

from textkit.dedupe import dedupe


class DedupeTest(unittest.TestCase):
    def test_keeps_first(self):
        self.assertEqual(dedupe(["a", "b", "A ", "c", "b"]), ["a", "b", "c"])

    def test_whitespace(self):
        self.assertEqual(dedupe(["a  b", "a b", "a\tb"]), ["a  b"])

    def test_compatibility_forms(self):
        self.assertEqual(dedupe(["\uff21BC", "ABC"]), ["\uff21BC"])

    def test_empty(self):
        self.assertEqual(dedupe([]), [])

    def test_casefold(self):
        self.assertEqual(dedupe(["Stra\u00dfe", "STRASSE"]), ["Stra\u00dfe"])

    def test_stats(self):
        stats = {}
        dedupe(["x", "y", "X", "x "], stats)
        self.assertEqual(stats, {"x": 3})


if __name__ == "__main__":
    unittest.main()
