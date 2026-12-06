# Valid configurations for a hyperparameter sweep

**Level:** easy   **Teaches:** backtracking, choose-explore-unchoose, pruning a branch early

## Task

A sweep has parameters in a fixed order. `space[i] = [name, values]` lists parameter `i`'s name and its values.
Some combinations are known to fail: each entry of `forbidden` is a pair `[[name_a, value_a], [name_b, value_b]]`,
meaning no configuration may set both. Return every valid configuration, each as the list of its values in parameter
order, in **lexicographic order of value positions**: the first parameter changes slowest, and each parameter's values
are tried in the order given.

## Arguments

| Name        | Type               | Role                                                        |
| ----------- | ------------------ | ----------------------------------------------------------- |
| `space`     | `list[list]`       | `[name, values]` per parameter; names distinct; at least one value each |
| `forbidden` | `list[list[list]]` | pairs of `[name, value]` that may not appear together; two different names |
| returns     | `list[list]`       | the valid configurations, in the order described            |

## Example

```
space     = [["lr", [1e-3, 1e-4]], ["batch", [32, 256]], ["opt", ["sgd", "adam"]]]
forbidden = [[["lr", 1e-3], ["batch", 256]], [["batch", 32], ["opt", "sgd"]]]
result = [[0.001, 32, "adam"],
          [0.0001, 32, "adam"], [0.0001, 256, "sgd"], [0.0001, 256, "adam"]]
```

## How to think about it

Choose a value for the first parameter, then the second, and so on. Each time you choose, check the forbidden pairs
that involve the parameter you just set and one already set. If one is broken, **stop**: no completion of this partial
configuration can be valid, so skip the whole subtree.

## Tests

One parameter, no forbidden pairs (the full product), a forbidden pair that removes everything, repeated forbidden
pairs, and random spaces. Benchmark: 9 parameters of 6 values each (10 million combinations) where forbidden pairs
among the first parameters leave a few thousand valid ones. `bench` fails if the median is over **1,500 ms** in Python;
generating every combination and filtering it afterwards takes about a minute.
