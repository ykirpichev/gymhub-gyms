# Score a forest out of bag

Plot the out-of-bag error of a random forest against its number of trees, to decide when to stop adding them.

- `samples[t]` lists the row indices drawn (with repetition) to train tree `t`.
- `votes[t][i]` is the class tree `t` predicts for row `i`, for **every** row, including the rows it was trained on.
- `y[i]` is the true class, from 0 to `classes − 1`.

After each number of trees `1, 2, …, T`, a row's out-of-bag prediction is the majority class among the trees so far that did **not** draw it (ties: the smaller class). The error is the share of wrong predictions among the rows that have at least one such tree. Return the list of `T` errors, with `None` while no row has one.

The large case has 400 trees and 5,000 rows. Recounting all votes after every tree is too slow in Python.
