import math


def solve(nodes: list[list[float | int | str]]) -> list[float | list[float]]:
    val: list[float] = []
    for node in nodes:
        op = node[0]
        if op == "input":
            val.append(float(node[1]))
        elif op in ("add", "sub", "mul", "div"):
            x, y = val[int(node[1])], val[int(node[2])]
            val.append({"add": x + y, "sub": x - y, "mul": x * y, "div": x / y if op == "div" else 0.0}[op])
        elif op == "tanh":
            val.append(math.tanh(val[int(node[1])]))
        elif op == "exp":
            val.append(math.exp(val[int(node[1])]))
        elif op == "log":
            val.append(math.log(val[int(node[1])]))
        elif op == "relu":
            val.append(max(0.0, val[int(node[1])]))
        elif op == "pow":
            val.append(val[int(node[1])] ** float(node[2]))
        else:
            raise ValueError(op)
    grad = [0.0] * len(nodes)
    grad[-1] = 1.0
    for i in reversed(range(len(nodes))):
        node, g = nodes[i], grad[i]
        op = node[0]
        if op == "input" or g == 0.0:
            continue
        a = int(node[1])
        if op == "add":
            grad[a] += g
            grad[int(node[2])] += g
        elif op == "sub":
            grad[a] += g
            grad[int(node[2])] -= g
        elif op == "mul":
            b = int(node[2])
            grad[a] += g * val[b]
            grad[b] += g * val[a]
        elif op == "div":
            b = int(node[2])
            grad[a] += g / val[b]
            grad[b] -= g * val[a] / val[b] ** 2
        elif op == "tanh":
            grad[a] += g * (1 - val[i] ** 2)
        elif op == "exp":
            grad[a] += g * val[i]
        elif op == "log":
            grad[a] += g / val[a]
        elif op == "relu":
            grad[a] += g if val[a] > 0 else 0.0
        elif op == "pow":
            k = float(node[2])
            if k != 0:
                grad[a] += g * k * val[a] ** (k - 1)
    leaves = [grad[i] for i, node in enumerate(nodes) if node[0] == "input"]
    return [val[-1], leaves]
