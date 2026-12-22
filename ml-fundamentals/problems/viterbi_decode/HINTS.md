## Hint 1

Take logs under `np.errstate(divide="ignore")`; `-inf` then means impossible, and `max` and `+` handle it correctly.

## Hint 2

Store one backpointer per time and state. Copying whole paths, as in the lesson, is quadratic in the length.

## Hint 3

One step in NumPy: `options = score[:, None] + log_move`, then `argmax` and `max` over axis 0.
