import math


def solve(program: list[list[float | str]], output: str) -> list[float | dict[str, float]]:
    nodes = {ins[0]: ins for ins in program}
    order: list[str] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        stack = [(name, False)]
        while stack:
            cur, done = stack.pop()
            if done:
                order.append(cur)
                continue
            if cur in seen:
                continue
            seen.add(cur)
            stack.append((cur, True))
            ins = nodes[cur]
            if ins[1] not in ("input", "const"):
                for arg in reversed(ins[2:]):
                    assert isinstance(arg, str)
                    if arg not in seen:
                        stack.append((arg, False))

    visit(output)
    val: dict[float | str, float] = {}
    for name in order:
        ins = nodes[name]
        op = ins[1]
        if op in ("input", "const"):
            val[name] = float(ins[2])
            continue
        a = val[ins[2]]
        if op in ("add", "sub", "mul", "div"):
            b = val[ins[3]]
        if op == "add":
            val[name] = a + b
        elif op == "sub":
            val[name] = a - b
        elif op == "mul":
            val[name] = a * b
        elif op == "div":
            val[name] = a / b
        elif op == "neg":
            val[name] = -a
        elif op == "exp":
            val[name] = math.exp(a)
        elif op == "log":
            val[name] = math.log(a)
        elif op == "tanh":
            val[name] = math.tanh(a)
        elif op == "relu":
            val[name] = a if a > 0 else 0.0
    grad = {name: 0.0 for name in order}
    grad[output] = 1.0
    for name in reversed(order):
        ins = nodes[name]
        op = ins[1]
        if op in ("input", "const"):
            continue
        g = grad[name]
        a_name = ins[2]
        assert isinstance(a_name, str)
        a = val[a_name]
        if op in ("add", "sub", "mul", "div"):
            b_name = ins[3]
            assert isinstance(b_name, str)
            b = val[b_name]
            if op == "add":
                grad[a_name] += g
                grad[b_name] += g
            elif op == "sub":
                grad[a_name] += g
                grad[b_name] -= g
            elif op == "mul":
                grad[a_name] += g * b
                grad[b_name] += g * a
            else:
                grad[a_name] += g / b
                grad[b_name] -= g * a / (b * b)
        elif op == "neg":
            grad[a_name] -= g
        elif op == "exp":
            grad[a_name] += g * val[name]
        elif op == "log":
            grad[a_name] += g / a
        elif op == "tanh":
            grad[a_name] += g * (1.0 - val[name] ** 2)
        elif op == "relu":
            grad[a_name] += g if a > 0 else 0.0
    inputs = [str(ins[0]) for ins in program if ins[1] == "input"]
    return [val[output], {name: grad.get(name, 0.0) for name in inputs}]
