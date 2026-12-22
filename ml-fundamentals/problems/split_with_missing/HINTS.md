## Hint 1

For one feature: sort the rows that have a value, and keep the gradient and hessian sums of the missing rows aside.

## Hint 2

Sweep once. At every boundary evaluate two candidates: missing sums added to the left, or to the right.

## Hint 3

`G` and `H` include the missing rows whatever the feature.
