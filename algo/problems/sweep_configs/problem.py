import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500}


def reference(space, forbidden):
    index = {name: i for i, (name, _) in enumerate(space)}
    banned = set()
    for (na, va), (nb, vb) in forbidden:
        i, j = index[na], index[nb]
        if i > j:
            (i, va), (j, vb) = (j, vb), (i, va)
        banned.add((i, repr(va), j, repr(vb)))
    out, chosen = [], []

    def place(j):
        if j == len(space):
            out.append(list(chosen))
            return
        for v in space[j][1]:
            key = repr(v)
            if any((i, repr(chosen[i]), j, key) in banned for i in range(j)):
                continue
            chosen.append(v)
            place(j + 1)
            chosen.pop()

    place(0)
    return out


def _case(seed, n_params, n_values, constrained, density, name):
    rng = random.Random(seed)
    space = [[f"p{i}", [v * 10 + i for v in range(n_values)]] for i in range(n_params)]
    forbidden = []
    for i in range(constrained):
        for j in range(i + 1, constrained):
            for a in space[i][1]:
                for b in space[j][1]:
                    if rng.random() < density:
                        pair = [[space[i][0], a], [space[j][0], b]]
                        forbidden.append(pair if rng.random() < 0.5 else pair[::-1])
    return {"_name": name, "space": space, "forbidden": forbidden}


def functional_cases():
    return [
        {"_name": "example", "space": [["lr", [1e-3, 1e-4]], ["batch", [32, 256]], ["opt", ["sgd", "adam"]]],
         "forbidden": [[["lr", 1e-3], ["batch", 256]], [["batch", 32], ["opt", "sgd"]]]},
        {"_name": "one parameter", "space": [["seed", [0, 1, 2]]], "forbidden": []},
        {"_name": "no rules: the full product", "space": [["a", [1, 2]], ["b", ["x", "y", "z"]]], "forbidden": []},
        {"_name": "everything forbidden", "space": [["a", [1]], ["b", [2]]], "forbidden": [[["b", 2], ["a", 1]]]},
        {"_name": "a rule named last-first", "space": [["a", [1, 2]], ["b", [1, 2]], ["c", [1, 2]]],
         "forbidden": [[["c", 1], ["a", 2]], [["c", 1], ["a", 2]]]},
        {"_name": "string and number values", "space": [["a", [1, "1"]], ["b", [0, 1]]], "forbidden": [[["a", "1"], ["b", 0]]]},
        _case(1, 4, 3, 4, 0.3, "random 4 x 3"),
        _case(2, 6, 4, 6, 0.25, "random 6 x 4"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 9, 6, 5, 0.55, "perf")


def build() -> Problem:
    return Problem(
        slug="sweep_configs",
        title="Valid configurations for a hyperparameter sweep",
        difficulty="easy",
        summary="Backtracking with pruning: list every sweep configuration that avoids forbidden pairs, cutting a branch as soon as it breaks a rule.",
        params=["space", "forbidden"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["backtracking", "recursion"],
    )
