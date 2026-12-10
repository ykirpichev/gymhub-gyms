"""check_summary.py: what the public validation log may show."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import check_summary as cs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SECRET = "SENTINEL-hidden-test-output"


def run(kind, report=None, raw=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "report.json")
        if raw is not None:
            open(path, "wb").write(raw)
        elif report is not None:
            json.dump(report, open(path, "w"))
        done = subprocess.run([sys.executable, os.path.join(HERE, "check_summary.py"), kind, path],
                              capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


class EnvSummary(unittest.TestCase):
    def test_ok_report(self):
        code, out = run("env", {"checks": [{"check": "starter", "ok": True, "status": "failed"},
                                           {"check": "reference", "ok": True, "status": "passed"}]})
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), ["ok  starter: failed", "ok  reference: passed", "2 checks, 0 failed"])

    def test_sentinels_never_reach_the_log(self):
        report = {"checks": [{"check": "wrong/a.sh", "ok": False, "status": SECRET, "error": SECRET, "log": SECRET,
                              "stderr": SECRET, "output": SECRET},
                             {"check": SECRET + " ;rm", "ok": True, "status": "passed"},
                             {"check": "reference", "ok": "yes", "status": ["unhashable"]},
                             {"check": "x", "ok": True, "status": {"a": 1}}],
                  "error": SECRET}
        code, out = run("env", report)
        self.assertEqual(code, 1)
        self.assertNotIn("SENTINEL", out)
        self.assertNotIn("Traceback", out)
        self.assertIn("BAD wrong/a.sh: other", out)
        self.assertIn("BAD reference: other", out)  # ok must be exactly true
        self.assertIn("BAD x: other", out)  # ok but an unhashable status: failed
        self.assertIn("4 checks, 3 failed", out)

    def test_malformed_reports_fail_cleanly(self):
        cases = [None, b"", b"{", b"[]", json.dumps({"checks": None}).encode(), json.dumps({"checks": "x"}).encode(),
                 json.dumps({"checks": []}).encode(), json.dumps({"checks": [1]}).encode(),
                 json.dumps({"checks": [{"check": "a", "ok": True}] * (cs.MAX_CHECKS["env"] + 1)}).encode(),
                 json.dumps({"checks": [{"check": "a", "ok": True}], "pad": SECRET * 1}).encode()[:-1],
                 b"x" * (cs.MAX_BYTES + 1)]
        for raw in cases:
            with self.subTest(raw=None if raw is None else raw[:40]):
                if raw is None:
                    code, out = run("env")  # no report file at all
                else:
                    code, out = run("env", raw=raw)
                self.assertEqual(code, 1)
                self.assertTrue(out.startswith("BAD "), out)
                self.assertNotIn("Traceback", out)
                self.assertNotIn("SENTINEL", out)

    def test_an_ok_row_with_a_missing_or_unknown_status_fails_on_its_own(self):
        for status in (None, {}, [], "unrecognized", "", 1, True, "PASSED"):
            with self.subTest(status=status):
                code, out = run("env", {"checks": [{"check": "reference", "ok": True, "status": status}]})
                self.assertEqual(code, 1)
                self.assertEqual(out.splitlines(), ["BAD reference: other", "1 checks, 1 failed"])
        code, out = run("env", {"checks": [{"check": "reference", "ok": True}]})  # no status key
        self.assertEqual((code, out.splitlines()[0]), (1, "BAD reference: other"))

    def test_deeply_nested_json_is_unreadable_not_a_traceback(self):
        code, out = run("env", raw=b"[" * 100000 + b"]" * 100000)
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("BAD report is not readable JSON"), out[:200])
        self.assertNotIn("Traceback", out)

    def test_rows_are_bounded(self):
        code, out = run("env", {"checks": [{"check": f"c{i}", "ok": True, "status": "passed"} for i in range(cs.MAX_CHECKS["env"])]})
        lines = out.splitlines()
        self.assertEqual(code, 0)
        self.assertEqual(len(lines), cs.MAX_ROWS + 2)
        self.assertIn("more rows not shown", lines[-2])


class GymkitSummary(unittest.TestCase):
    def test_only_failures_with_slug_lang_and_kind(self):
        report = {"ok": False, "checks": [
            {"slug": "two_sum", "lang": "python", "what": "reference", "ok": True, "detail": SECRET},
            {"slug": "two_sum", "lang": "cpp", "what": "starter", "ok": False, "detail": SECRET},
            {"slug": "lesson", "lang": "", "what": "kind", "ok": False, "detail": SECRET}]}
        code, out = run("gymkit", report)
        self.assertEqual(code, 1)
        self.assertNotIn("SENTINEL", out)
        self.assertEqual(out.splitlines(), ["BAD two_sum cpp starter", "BAD lesson kind", "3 checks, 2 failed"])

    def test_a_real_sized_gym_report_fits(self):
        code, out = run("gymkit", {"checks": [{"slug": f"s{i}", "lang": "python", "what": "reference", "ok": True} for i in range(900)]})
        self.assertEqual((code, out.splitlines()), (0, ["900 checks, 0 failed"]))

    def test_bad_language_names_are_masked(self):
        code, out = run("gymkit", {"checks": [{"slug": "a", "lang": SECRET, "what": "starter", "ok": False}]})
        self.assertIn("BAD a ? starter", out)
        self.assertNotIn("SENTINEL", out)


if __name__ == "__main__":
    unittest.main()
