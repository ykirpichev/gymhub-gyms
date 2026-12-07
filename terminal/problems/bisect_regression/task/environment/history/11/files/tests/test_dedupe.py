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


if __name__ == "__main__":
    unittest.main()
