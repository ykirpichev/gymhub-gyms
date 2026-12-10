"""Regression tests for task_platforms.py (run by the validate workflow):
python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import task_platforms as tp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def meta(**requires):
    return {"env": {"requires": {"cpus": 1, **requires}}}


def index(*platforms, attestation=True):
    entries = [{"platform": {"os": p.split("/")[0], "architecture": p.split("/")[1]}} for p in platforms]
    if attestation:
        entries.append({"platform": {"os": "unknown", "architecture": "unknown"}})
    return {"mediaType": "application/vnd.oci.image.index.v1+json", "manifests": entries}


class Platforms(unittest.TestCase):
    def test_absent_arch_builds_both(self):
        self.assertEqual(tp.platforms(meta()), tp.BOTH)
        self.assertEqual(tp.platforms({"env": {}}), tp.BOTH)
        self.assertEqual(tp.platforms({}), tp.BOTH)

    def test_named_arch_builds_only_that(self):
        self.assertEqual(tp.platforms(meta(arch="amd64")), ("linux/amd64",))
        self.assertEqual(tp.platforms(meta(arch="arm64")), ("linux/arm64",))

    def test_explicit_malformed_arch_is_an_error_not_absent(self):
        for bad in (None, "", "x86_64", "AMD64", "riscv64", ["amd64"], {"a": 1}, True, 64):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tp.platforms(meta(arch=bad))
        with self.assertRaises(ValueError):
            tp.platforms({"env": {"requires": ["amd64"]}})


class CachedImage(unittest.TestCase):
    def test_a_cached_image_is_reused_only_with_the_same_platforms(self):
        both, amd = index(*tp.BOTH), index("linux/amd64")
        self.assertTrue(tp.matches(meta(), both))
        self.assertTrue(tp.matches(meta(arch="amd64"), amd))
        self.assertFalse(tp.matches(meta(arch="arm64"), amd))  # cached amd64 image, requirement changed to arm64
        self.assertFalse(tp.matches(meta(), amd))               # requirement removed: both are needed again
        self.assertFalse(tp.matches(meta(arch="amd64"), both))  # an image with more platforms than asked
        self.assertFalse(tp.matches(meta(), {"mediaType": "application/vnd.oci.image.manifest.v1+json"}))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            problem, raw = os.path.join(tmp, "problem.json"), os.path.join(tmp, "raw.json")
            run = lambda *args: subprocess.run([sys.executable, os.path.join(HERE, "task_platforms.py"), *args],  # noqa: E731
                                               capture_output=True, text=True)
            json.dump(meta(arch="amd64"), open(problem, "w"))
            json.dump(index("linux/amd64"), open(raw, "w"))
            self.assertEqual(run("platforms", problem).stdout.strip(), "linux/amd64")
            self.assertEqual(run("matches", problem, raw).returncode, 0)
            json.dump(meta(arch="arm64"), open(problem, "w"))
            self.assertEqual(run("matches", problem, raw).returncode, 1)
            json.dump(meta(arch=None), open(problem, "w"))
            self.assertEqual(run("platforms", problem).returncode, 2)


if __name__ == "__main__":
    unittest.main()
