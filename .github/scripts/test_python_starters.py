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


class PythonStarters(unittest.TestCase):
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
                            self.assertIsNotNone(arg.annotation, f"Missing type for {arg.arg}")
                    self.assertIsNotNone(fn.returns, "Missing return type")
                    if name in solutions:
                        impl = solutions[name]
                        self.assertTrue(ast.dump(args) == ast.dump(impl.args), "Parameter mismatch")
                        self.assertIsNotNone(impl.returns, "Missing reference return type")
                        self.assertTrue(
                            ast.dump(fn.returns) == ast.dump(impl.returns), "Return type mismatch"
                        )
