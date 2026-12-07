import unittest

from weights import LoadingCache


class CacheTest(unittest.TestCase):
    def test_loads_once(self):
        calls = []
        cache = LoadingCache(lambda k: calls.append(k) or k.upper())
        self.assertEqual(cache.get("a"), "A")
        self.assertEqual(cache.get("a"), "A")
        self.assertEqual(calls, ["a"])


if __name__ == "__main__":
    unittest.main()
