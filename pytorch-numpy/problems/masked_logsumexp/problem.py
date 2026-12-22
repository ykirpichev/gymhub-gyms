import json
from pathlib import Path

from gymkit.spec import Problem

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "grader.json").read_text())


def reference(x, mask):
    import numpy as np

    # Reduction starts at -inf, including rows without any visible elements.
    values = np.asarray(x, dtype=np.float64)
    return np.logaddexp.reduce(values, axis=1, where=np.asarray(mask, dtype=bool), initial=-np.inf)


def functional_cases():
    return [{"_name": case.get("name") or f"case {index + 1}", **case["args"]} for index, case in enumerate(SPEC["cases"])]


def build() -> Problem:
    return Problem(
        slug=SPEC["slug"], title=SPEC["title"], difficulty=SPEC["difficulty"], summary=SPEC.get("summary", ""),
        params=SPEC["params"], reference=reference, functional_cases=functional_cases,
    )
