# Hints for Filter log lines without catastrophic backtracking

## Hint 1

Turn each piece of the pattern into a small automaton fragment with one entry and one exit: a character, a sequence of fragments, a choice between two, a loop. How do you wire each one?

## Hint 2

Parse with three mutually recursive functions: alternation (sequences joined by `|`), sequence (items one after
another, possibly none), item (an atom followed by any number of `*`). Each returns `(start, end)` states.

## Hint 3

Simulate with a set of states. "Empty closure" (all states reachable by empty edges) is a depth-first search; do it
after the start and after every character. Stop early if the set becomes empty.
