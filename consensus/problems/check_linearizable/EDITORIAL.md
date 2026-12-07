#### Idea
Linearizability asks whether the history *could* have come from a single copy. Search for a witness order: at each step,
the operations that may go next are those that started before every remaining operation ended (nothing remaining is
forced to precede them). Apply a write; accept a read only if it returns the current value. Memoising on the set of
placed operations and the register value turns many repeated sub-searches into one; this is the
Wing–Gong–Lowe algorithm that Porcupine speeds up further by splitting histories per key.

#### Using it
Record every client operation in a test, with a timestamp before the request and after the answer, while a nemesis
partitions and pauses nodes. A stale read from a deposed leader shows up as a read that ended after a newer write ended
but returned the old value: exactly the third and seventh tests.

#### Complexity
Exponential in the worst case (the problem is NP-complete), at most `2^n × values` states with memoisation, which is
fine for short histories per key.
