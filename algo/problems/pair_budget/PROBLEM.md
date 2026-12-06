# Pairs of models that fit one GPU

**Level:** easy   **Teaches:** sorting, two pointers moving toward each other, counting pairs in one pass

## Task

A serving team wants to co-locate two models on one GPU. Model `i` needs `sizes[i]` GB. Count the pairs of
**different** models `i < j` with `sizes[i] + sizes[j] <= budget`.

## Arguments

| Name     | Type        | Role                                  |
| -------- | ----------- | ------------------------------------- |
| `sizes`  | `list[int]` | memory per model, each `>= 1`; any order |
| `budget` | `int`       | GPU memory in GB                      |
| returns  | `int`       | the number of pairs that fit          |

## Example

```
sizes = [30, 10, 50, 20, 45]   budget = 60
fit:      10+20  10+30  10+45  10+50  20+30
too big:  20+45  20+50  30+45  30+50  45+50
result = 5
```

## How to think about it

Sort the sizes. Put one pointer on the smallest and one on the largest. If they fit together, the smallest also fits
with **everything** between them, so you can count all those pairs at once and move on.

## Tests

No pairs, one model, everything fits, equal sizes, pairs that exactly meet the budget, and random inputs.
Benchmark: 200,000 models. `bench` fails if the median is over **800 ms** in Python; checking every pair takes
hours.
