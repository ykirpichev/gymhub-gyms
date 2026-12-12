#### The idea
Reverse mode is two passes over a topological order. The forward pass computes every value. The reverse pass
starts with $\partial\,\text{out}/\partial\,\text{out} = 1$ and visits nodes from the output back to the inputs; each
node multiplies its gradient by its local derivatives and **adds** the result into its arguments' gradients.
Visiting in reverse topological order guarantees that a node's gradient is complete (every consumer has added
its share) before the node passes it on.

```mermaid
flowchart RL
  out["z = y + x"] -- "1" --> y["y = x * x"]
  out -- "1" --> x["x = 3"]
  y -- "x + x = 6" --> x
```

*The example: x receives 1 from the addition and 3 + 3 from the multiplication, 7 in total.*

#### A solution
```python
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
```

This solution uses an explicit stack for the depth-first search, so a long chain does not hit Python's
recursion limit. The rest is a table of local derivatives:

| op | ∂/∂a | ∂/∂b |
|---|---|---|
| add | 1 | 1 |
| sub | 1 | −1 |
| mul | b | a |
| div | 1/b | −a/b² |
| exp | exp(a) | |
| log | 1/a | |
| tanh | 1 − tanh²(a) | |
| relu | 1 if a > 0 else 0 | |

#### What it costs
Both passes are linear in the number of instructions: reverse mode gets the gradient with respect to every
input for the price of about one extra evaluation. PyTorch's engine does the same, with tensors instead of
numbers and vector-Jacobian products instead of scalar derivatives, plus dependency counts so it can run
independent branches on different devices at once.

#### Pitfalls
- Walking the list backwards instead of a real topological order: it works only when the list happens to be
  sorted.
- Assigning gradients with `=`: a variable used twice keeps only the last contribution. In `mul x x`, both
  arguments are `x`, so it must receive `g * x` twice.
- Using the input value instead of the output value for `tanh`'s derivative (`1 − tanh²`, not `1 − a²`).
