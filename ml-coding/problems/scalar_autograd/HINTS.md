## Hint 1

One forward loop computes every value; one backward loop over `reversed(range(len(nodes)))` pushes gradients.

## Hint 2

Accumulate with `+=`: `["mul", 0, 0]` must give node 0 two contributions.

## Hint 3

Reuse saved forward values: `tanh` needs its output, `pow` and `log` their input.
