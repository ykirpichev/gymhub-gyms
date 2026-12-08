# Hints for Order the fine-tuning queue

## Hint 1

Take two jobs that run next to each other. If you swap them, whose completion times change?

## Hint 2

Write down the cost of `a` before `b` and of `b` before `a`. The difference depends only on `w_a, l_a, w_b, l_b`.

## Hint 3

Sort by `weight / minutes`, largest first. In C++ and Rust compare `w_a · l_b` with `w_b · l_a` instead of
dividing.
