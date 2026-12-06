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
The solution above uses an explicit stack for the depth-first search, so a long chain does not hit Python's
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
