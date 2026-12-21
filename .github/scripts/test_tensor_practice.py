"""Regression checks for the PyTorch and NumPy course. Run with GymHub installed."""

import ast
import itertools
import json
import re
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

from gymhub import kinds

COURSE = Path(__file__).resolve().parents[2] / "pytorch-numpy"
PROBLEMS = COURSE / "problems"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interfaces(source):
    return {
        fn.name: (ast.dump(fn.args), ast.dump(fn.returns) if fn.returns else None)
        for fn in ast.walk(ast.parse(source))
        if isinstance(fn, ast.FunctionDef) and fn.name in {"solve", "forward", "backward"}
    }


class TensorPractice(unittest.TestCase):
    def test_typed_examples_match_reference_and_starter(self):
        for path in PROBLEMS.glob("*/starter/solution.py"):
            problem = path.parents[1]
            with self.subTest(slug=problem.name):
                starter = interfaces(path.read_text())
                solution = (problem / "solution/solution.py").read_text().strip()
                self.assertIn("solve", starter)
                self.assertEqual(starter, interfaces(solution))
                self.assertIn(f"```python\n{solution}\n```", (problem / "EDITORIAL.md").read_text())

    def test_questions_reject_near_misses(self):
        # The upload validator checks key structure. Exercise the actual response paths too.
        for path in PROBLEMS.glob("*/answer.json"):
            with self.subTest(slug=path.parent.name):
                meta = load(path.parent / "problem.json")
                kind, key = meta["kind"], load(path)

                def check(response, expected):
                    result = kinds.grade(kind, meta, key, response, ai=False)
                    self.assertIs(result["ok"], expected)
                    self.assertEqual(key["explanation"] in result["feedback"], expected)

                if kind == "choice":
                    options = [item["id"] for item in meta["choices"]]
                    for count in range(1, (len(options) if meta["multiple"] else 1) + 1):
                        for picked in itertools.combinations(options, count):
                            check(list(picked), set(picked) == set(key["correct"]))
                elif kind == "order":
                    order = key["order"]
                    check(order, True)
                    for i in range(len(order) - 1):
                        swapped = order.copy()
                        swapped[i], swapped[i+1] = swapped[i+1], swapped[i]
                        check(swapped, False)
                elif kind == "match":
                    pairs = key["pairs"]
                    check(pairs, True)
                    for prompt, answer in pairs.items():
                        for option in meta["options"]:
                            if option["id"] != answer:
                                check({**pairs, prompt: option["id"]}, False)
                elif kind == "fill":
                    response = {k: v["answers"][0] for k, v in key["blanks"].items()}
                    check(response, True)
                    for k in response:
                        check({**response, k: "-999"}, False)
                elif kind == "answer":
                    for answer in key["answers"]:
                        check(answer, True)
                    check("-999", False)
                    if key.get("match") == "number":
                        check("nan", False)
                else:
                    self.fail(f"Add a response check for {kind}")

    # CI runs from the gyms root. Its triton/ course would shadow the library
    # that PyTorch probes when torch.func loads Dynamo.
    @patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != COURSE.parent])
    def test_idiom_examples(self):
        import numpy as np
        import torch

        tracks = load(COURSE / "gym.json")["tracks"]
        chapter, = [t for t in tracks if "idioms_lesson" in t["exercises"]]
        for slug in chapter["exercises"]:
            directory = PROBLEMS / slug
            if load(directory / "problem.json")["kind"] != "lesson":
                continue
            examples = re.findall(r"```python\n(.*?)\n```", (directory / "PROBLEM.md").read_text(), re.S)
            self.assertTrue(examples, slug)
            for i, code in enumerate(examples, 1):
                with self.subTest(slug=slug, example=i):
                    exec(compile(code, f"{slug} example {i}", "exec"), {"np": np, "torch": torch})

    @patch.object(sys, "path", [p for p in sys.path if Path(p).resolve() != COURSE.parent])
    def test_grading_contracts(self):
        from types import SimpleNamespace

        import numpy as np
        import torch
        from gymkit.gym import load_gym

        gym = load_gym(COURSE)
        windows = gym.load("sliding_windows")

        def copied(x, window, step):
            rows = np.lib.stride_tricks.sliding_window_view(x, window)[::step].copy()
            return rows, rows.mean(1)

        with self.assertRaisesRegex(AssertionError, "share storage"):
            windows.call(SimpleNamespace(solve=copied), [[1, 2, 3], 2, 1])
        custom = gym.load("logsumexp_function")
        with self.assertRaisesRegex(AssertionError, "LogSumExp"):
            custom.call(SimpleNamespace(solve=torch.logsumexp), [[[1., 2.]], [1.]])
        packed = gym.load("packed_sums")
        for output in ([3], torch.tensor([3.]), torch.tensor([[3]])):
            with self.subTest(output=output), self.assertRaises(AssertionError):
                packed.call(SimpleNamespace(solve=lambda *_: output), [[1, 2], [2]])

    def test_lesson_examples(self):
        for slug in ("indexing_lesson", "permute_strides", "token_project"):
            statement = (PROBLEMS / slug / "PROBLEM.md").read_text()
            blocks = re.findall(r"```python\n(.*?)\n```", statement, re.S)
            self.assertTrue(blocks, slug)
            for block in blocks:
                with self.subTest(slug=slug):
                    exec(compile(block, slug, "exec"), {})

    def test_track_predictions(self):
        # These values are independently worked out, separate from the private keys.
        predictions = {
            "crop_alias": sum(range(12)) - (1 + 5 + 9),
            "perfect_mse": (4**2 + 4**2) / 4,
            "vote_collision": 4 + 1 + 3,
            "detached_price": 4 / 2,
            "stale_gradient": 2 - 0.25 * (8 + 4),
            "shifted_scores": 1 / 2,
            "branch_hook": 2 * 6 + 4,
            "vanishing_step": 1,
            "cache_miss_trace": 2,
            "padding_bill": (9 - 2) + (8 - 3),
            "rank_mean": (12 + 8) / (4 + 1),
        }
        ordered = [s for t in load(COURSE / "gym.json")["tracks"] for s in t["exercises"]]
        self.assertEqual(len(ordered), len(set(ordered)))
        self.assertEqual(set(ordered), {p.parent.name for p in PROBLEMS.glob("*/problem.json")})
        for slug, number in predictions.items():
            with self.subTest(slug=slug):
                problem = PROBLEMS / slug
                example, = re.findall(r"```python\n(.*?)\n```", (problem / "PROBLEM.md").read_text(), re.S)
                ast.parse(example)
                meta, key = load(problem / "problem.json"), load(problem / "answer.json")
                self.assertTrue(kinds.grade("answer", meta, key, str(number), ai=False)["ok"])
