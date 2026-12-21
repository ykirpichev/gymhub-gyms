import json
from pathlib import Path

from gymkit.spec import Problem

spec = json.loads(Path(__file__).with_name("grader.json").read_text())


def cases():
    import numpy as np

    return [{"_name": c["name"], **c["args"], "x": np.asarray(c["args"]["x"], dtype=np.float64)}
            for c in spec["cases"]]


def reference(x, window, step):
    import numpy as np

    if min(window, step) < 1:
        return "ValueError"
    rows = [x[i:i + window] for i in range(0, len(x) - window + 1, step)]
    windows = np.asarray(rows, dtype=np.float64).reshape(-1, window)
    return windows, windows.mean(axis=1)


def call(module, args):
    import numpy as np

    values, window, step = args
    x = np.asarray(values, dtype=np.float64)
    if min(window, step) < 1:
        try:
            module.solve(x, window, step)
        except ValueError:
            return "ValueError"
        raise AssertionError("Raise ValueError for a nonpositive window or step.")
    expected, averages = reference(values, window, step)
    for source in (x.copy(), np.repeat(x, 2)[::2]):
        windows, means = module.solve(source, window, step)
        assert isinstance(windows, np.ndarray), "Return the window matrix as an ndarray."
        if len(x) >= window:
            assert np.shares_memory(windows, source), "The windows must share storage with the input."
        np.testing.assert_array_equal(windows, expected)
        np.testing.assert_allclose(means, averages)
    return windows, means


def build():
    return Problem(
        slug=spec["slug"], title=spec["title"], difficulty=spec["difficulty"], summary=spec["summary"],
        params=spec["params"], reference=reference, functional_cases=cases, call=call,
    )
