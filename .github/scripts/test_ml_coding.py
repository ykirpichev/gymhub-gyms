"""Keep ML Coding's examples, typed interfaces and grading behavior aligned."""

import ast
import itertools
import json
import math
from pathlib import Path
import runpy
import unittest

import numpy as np

from gymhub import kinds
from gymkit.compare import default_compare

ROOT = Path(__file__).resolve().parents[2] / "ml-coding"
PROBLEMS = ROOT / "problems"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def solve_for(slug):
    return runpy.run_path(str(PROBLEMS / slug / "solution" / "solution.py"))["solve"]


def signatures(source):
    return {
        node.name: (ast.dump(node.args), ast.dump(node.returns))
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and (node.name == "__init__" or not node.name.startswith("_"))
    }


class MLCoding(unittest.TestCase):
    def test_course_material(self):
        slugs = [s for track in load(ROOT / "gym.json")["tracks"] for s in track["exercises"]]
        self.assertCountEqual(slugs, [p.parent.name for p in PROBLEMS.glob("*/problem.json")])
        for slug in slugs:
            with self.subTest(slug=slug):
                folder = PROBLEMS / slug
                meta = load(folder / "problem.json")
                self.assertTrue(meta["summary"].strip())
                if meta["kind"] != "code":
                    continue
                starter = (folder / "starter" / "solution.py").read_text()
                reference = (folder / "solution" / "solution.py").read_text().strip()
                published = signatures(reference)
                for name, signature in signatures(starter).items():
                    self.assertEqual(signature, published[name])
                self.assertIn(f"```python\n{reference}\n```", (folder / "EDITORIAL.md").read_text())
                self.assertIn("## Hint 2", (folder / "HINTS.md").read_text())

    def test_quiz_responses(self):
        # Answer the original prompts separately from reading the keys. Include common mistakes.
        expected = {
            "adam_first_step": (0.001 * 50 / (50 + 1e-8), 0.00316),
            "block_param_count": ((2*4096**2 + 2*4096*1024 + 3*4096*14336 + 8192) / 1e6, 218.2),
            "ann_recall": ((10+9+7+6)/40, 0.75),
            "adapter_budget": (12*2 + 2*8, 12*8),
            "padding_leak": (2, 0),
            "loss_overflow": (2000, "inf"),
            "bias_gradient": (3-2+5, 2),
            "head_mixup": (1, 10),
            "last_update": (7-6, 7),
            "backward_order": (list("dabecf"), list("daebcf")),
            "ann_knobs": (dict(p1="b", p2="d", p3="e", p4="a"), dict(p1="e", p2="d", p3="b", p4="a")),
            "mha_shapes": (
                dict(b1="10x512", b2="(8,10,64)", b3="8×10×10", b4="10 x 512"),
                dict(b1="10x512", b2="10x8x64", b3="8x10x10", b4="10x512"),
            ),
        }
        choices = {
            "attention_bugs": "acdf", "optimizer_truths": "bdf", "gradcheck_read": "c",
            "rope_property": "b", "ranking_tie": "d", "retry_trace": "b", "leaked_scaler": "c",
        }
        self.assertEqual(set(expected) | set(choices), {p.parent.name for p in PROBLEMS.glob("*/answer.json")})
        for slug in [*expected, *choices]:
            with self.subTest(slug=slug):
                folder = PROBLEMS / slug
                meta, key = load(folder / "problem.json"), load(folder / "answer.json")
                if slug in choices:
                    ids = [c["id"] for c in meta["choices"]]
                    inputs = [(list(c), set(c) == set(choices[slug]))
                              for n in range(1, (len(ids) if meta["multiple"] else 1) + 1)
                              for c in itertools.combinations(ids, n)]
                    self.assertTrue(any(valid for _, valid in inputs))
                else:
                    correct, incorrect = expected[slug]
                    inputs = [(correct, True), (incorrect, False)]
                for response, valid in inputs:
                    result = kinds.grade(meta["kind"], meta, key, response, ai=False)
                    self.assertIs(result["ok"], valid)
                    self.assertEqual(key["explanation"] in result["feedback"], valid)

    def test_expected_outputs_against_typed_solutions(self):
        for path in PROBLEMS.glob("*/grader.json"):
            slug = path.parent.name
            solve = solve_for(slug)
            for case in load(path)["cases"]:
                if "expected" in case:
                    with self.subTest(slug=slug, case=case["name"]):
                        default_compare(solve(**case["args"]), case["expected"], atol=1e-7, rtol=1e-7)

    def test_vectorized_counts_against_loop(self):
        solve = solve_for("confusion_counts")
        rng = np.random.default_rng(827)
        for size in (0, 1, 1000):
            labels = rng.integers(0, 5, (2, size))
            expected = np.zeros((6, 6), dtype=np.int64)
            for a, b in zip(*labels):
                expected[a, b] += 1
            actual = solve(*labels.tolist(), 6)
            self.assertEqual(actual.dtype, np.int64)
            np.testing.assert_array_equal(actual, expected)

    def test_chunking_invariance(self):
        solve = solve_for("chunked_logsumexp")
        scores = [-10000.0, -11.0, 10000.0, 9999.0, 10000.0]
        expected = np.logaddexp.reduce(scores)
        for i in range(len(scores)+1):
            self.assertAlmostEqual(solve([scores[:i], [], scores[i:]]), expected)

    def test_retrieval_against_full_sort(self):
        solve = solve_for("block_topk")
        rng = np.random.default_rng(42)
        docs = rng.integers(-2, 3, (37, 4)).tolist()
        q = [1, -1, 2, 0]
        order = sorted(range(len(docs)), key=lambda i: (-sum(x*y for x, y in zip(q, docs[i])), i))
        for block in [1, 3, 16, 37, 50]:
            for k in [0, 1, 7, 37]:
                self.assertEqual(solve(q, docs, k, block), order[:k])

    def test_losses_with_extreme_scores(self):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            losses, _ = solve_for("mlp_training_loop")(
                [[1.]], [1], [[0.]], [0.], [[0., 0.]], [1000., -1000.], 0.1, 1
            )
            self.assertEqual(losses, [2000.])
            tied = [[1e8], [1e8]]
            self.assertAlmostEqual(solve_for("in_batch_softmax")(tied, tied, 1., None), math.log(2))
            self.assertAlmostEqual(solve_for("contrastive_loss")(tied, tied, 1e-16), math.log(2))
