#### Approach

The tape is already topologically sorted, so the engine is two loops. Forward: compute each node's value from earlier
values and keep them all. Backward: seed the output's gradient with 1 and walk the tape backwards; each node adds
`upstream × local derivative` into each of its inputs. When the walk reaches a node, every later use has already
added its share, so its gradient is final.

Local derivatives reuse saved values: `tanh` uses its own output (`1 − z²`), `exp` its output, `log` and `pow`
their input. A real framework saves exactly these tensors, which is why activation memory matters in training.

#### Pitfalls

- `grad[a] = ...` instead of `+=`: wrong for `x * x` and for any shared node.
- `mul` with `a == b`: both branches must fire, giving `2 · g · x`.
- Visiting nodes in forward order during backward: an input's gradient is pushed before it is complete.

Time and memory are linear in the length of the tape: one forward and one backward visit per node.

**Interview focus:** the `+=` and why it is the chain rule; what is saved for backward.

**Follow-ups:** How would you extend this to tensors? (Each op gets a VJP, and gradients of broadcast inputs are
unbroadcast.) How does `torch.no_grad()` save memory? (No tape, so no saved activations.)
