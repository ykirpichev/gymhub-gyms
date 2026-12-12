# A scalar autograd engine

Build the backward pass of a tiny scalar autograd engine. The forward computation is given as a tape `nodes`, a list
in which node `i` is one of:

- `["input", value]`: a leaf with a float value;
- `["add", a, b]`, `["sub", a, b]`, `["mul", a, b]`, `["div", a, b]`: a binary op on earlier nodes `a` and `b`
  (indices smaller than `i`; `a` may equal `b`);
- `["tanh", a]`, `["exp", a]`, `["log", a]`, `["relu", a]`: a unary op;
- `["pow", a, k]`: node `a` raised to the constant float `k`.

The last node is the output. Return `[output_value, grads]`, where `grads` lists `d output / d leaf` for every
`input` node, in the order the inputs appear. Use `relu'(0) = 0`. A leaf that does not affect the output gets 0. Follow Python’s power convention for exponent zero, including `0 ** 0 = 1`. This constant has derivative zero.

Example: `x = 3`; `y = x * x`; output `y + x` → value 12 and gradient `2x + 1 = 7`:
`solve([["input", 3.0], ["mul", 0, 0], ["add", 1, 0]]) == [12.0, [7.0]]`.
