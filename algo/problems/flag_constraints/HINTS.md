# Hints for Feature flag constraints (2-SAT)

## Hint 1

Give each flag two nodes: "flag on" and "flag off". The rule `[a, b]` adds the edges `not a -> b` and `not b -> a`. A path from `x` to `y` now means "if `x` holds, `y` must hold".

## Hint 2

If "flag on" and "flag off" are in the same strongly connected component, each forces the other, so there is no answer. This test is also sufficient: if it never happens, a setting exists.

## Hint 3

Find the components with Tarjan's algorithm. It numbers components in reverse topological order (sinks first). For each flag, pick the condition whose component comes **later** in topological order, that is, the one with the smaller Tarjan number: choosing the side "downstream" never forces anything back upstream.
