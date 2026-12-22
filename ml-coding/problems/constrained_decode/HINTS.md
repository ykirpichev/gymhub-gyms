## Hint 1
Compute one table first: for each state and token, the state after the whole token, or nothing. Decoding then never looks at characters.

## Hint 2
You need `steps[state]`: the fewest tokens, `eos` included, that finish the output from `state`. It is 1 in accepting states. Which direction should a breadth-first search over the token table run?

## Hint 3
At step `t`, a token leading to state `s` leaves `T - t - 1` steps, so it is allowed when `steps[s] <= T - t - 1`. A state from which no accepting state can be reached has infinite `steps`.
