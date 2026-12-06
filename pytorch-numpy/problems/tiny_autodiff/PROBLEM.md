# Write a reverse-mode engine

Write the core of an autograd engine. A program is a list of instructions; each one defines a variable:

- `[name, "input", value]` or `[name, "const", value]`: a number.
- `[name, op, a, b]` with `op` in `"add"`, `"sub"`, `"mul"`, `"div"`: a binary operation on the variables named `a` and `b` (`a - b`, `a / b`).
- `[name, op, a]` with `op` in `"neg"`, `"exp"`, `"log"`, `"tanh"`, `"relu"`: a unary operation.

**The instructions may appear in any order**: an instruction can use a variable defined later in the list. There are no cycles. A variable may be used by many instructions, and the same variable may be both arguments (`["y", "mul", "x", "x"]`).

Write `solve(program, output)` that evaluates the variable named `output` and returns `[value, grads]`, where `grads` is a dict from the name of every `"input"` instruction to $\partial\,\text{output} / \partial\,\text{input}$ (0.0 for an input the output does not depend on). Use $\text{relu}'(0) = 0$.

```
solve([["z", "add", "y", "x"], ["y", "mul", "x", "x"], ["x", "input", 3.0]], "z")
->  [12.0, {"x": 7.0}]
```

No libraries are needed; `math` is enough.

#### What interviewers look for

- A topological order (depth-first search from the output) instead of trusting the list order.
- Gradients **accumulated** with `+=`, so a variable used twice gets both contributions.
- One forward pass that stores values, then one reverse pass in reverse topological order, each node pushing its gradient to its inputs.

#### Follow-ups

- How would you add `"pow"` with a constant exponent? With a variable exponent?
- Your engine walks the whole graph. How would you skip nodes that do not lead to any input?
- What is the cost of reverse mode for one output and `n` inputs, versus forward mode?
