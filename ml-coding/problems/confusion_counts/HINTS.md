## Hint 1

Sketch a grid and place one tally per message. What happens when two messages land in the same cell?

## Hint 2

Flatten a cell into a single ID. Which multiplier lets you recover its row and column by division and remainder?

## Hint 3

Try `np.bincount` with `minlength=classes * classes`. It keeps trailing classes that receive no messages.
