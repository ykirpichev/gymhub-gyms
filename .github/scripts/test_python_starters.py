"""Check Python task interfaces without importing learner code or GPU libraries."""

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def interfaces(path):
    def functions(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                yield from functions(node.body, node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and node.name != "__init__":
                    continue
                # Triton interprets annotations as compiler directives.
                if any(ast.unparse(d) == "triton.jit" for d in node.decorator_list):
                    continue
                yield prefix + node.name, node

    return dict(functions(ast.parse(path.read_text(encoding="utf-8")).body))


def call_signature(fn):
    """Compare parameter names, kinds and defaults independently of annotations."""
    args = fn.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if arg:
            arg.annotation = None
    return ast.dump(args)


class PythonStarters(unittest.TestCase):
    def check_type(self, annotation, label):
        self.assertIsNotNone(annotation, f"Missing type for {label}")
        self.assertNotIn(ast.unparse(annotation), {"Any", "list", "dict", "tuple", "set"})

    def test_task_signatures(self):
        starters = sorted(ROOT.glob("*/problems/*/starter/*.py"))
        self.assertTrue(starters)
        for path in starters:
            reference = path.parents[1] / "solution" / path.name
            solutions = interfaces(reference) if reference.is_file() else {}
            for name, fn in interfaces(path).items():
                with self.subTest(starter=str(path.relative_to(ROOT)), function=name):
                    args = fn.args
                    params = (*args.posonlyargs, *args.args, *args.kwonlyargs)
                    for arg in (*params, args.vararg, args.kwarg):
                        if arg and arg.arg not in ("self", "cls"):
                            self.check_type(arg.annotation, arg.arg)
                    self.check_type(fn.returns, "return")
                    if name in solutions:
                        self.assertTrue(
                            call_signature(fn) == call_signature(solutions[name]),
                            "Starter parameters differ from the reference",
                        )
