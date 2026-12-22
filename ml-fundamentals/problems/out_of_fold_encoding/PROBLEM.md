# Encode merchants without leaking

Implement target encoding for a training table and for the rows the model will score later.

- `train[i]` is the category of row `i`, `labels[i]` its label and `folds[i]` its fold.
- The encoding of a **training** row uses only rows from *other* folds, including its prior: `(sum + m · prior) / (count + m)`, where `prior` is the mean label of the rows outside the row's fold.
- The encoding of a **new** row in `new` uses all training rows and the overall mean label.
- A category with no rows to use gets the prior. `m ≥ 0`, and there are at least two folds.

Return `[train_encoding, new_encoding]`. The large case has 200,000 rows, 50,000 categories and 50 folds, so a pass over the table per fold and category is too slow.
