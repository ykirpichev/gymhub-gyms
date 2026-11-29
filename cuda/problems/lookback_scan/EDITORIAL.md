#### Idea
The walk accumulates aggregates until it can substitute a finished prefix. Whatever mixture of states the tiles are
in, the result is the same exclusive prefix; only the length of the walk changes.

#### Why it is fast
Tiles are processed roughly in order, so by the time tile `i` looks back, tiles a little further back have usually
published `P`. The expected walk is a handful of descriptors, all in L2. The data itself is read once and written
once, and there is a single kernel launch, against two full sweeps and several launches for the three-kernel scan.

#### On hardware
The descriptor packs status and value into one word so that it is read and written atomically; a tile that meets `X`
(nothing published yet) spins or yields. The operator has to be associative, but it does not need to be commutative,
because the walk combines tiles in order.

#### Pitfalls
- Adding the *aggregate* of a `P` tile instead of its prefix, or continuing to walk after it.
- Counting tile `i` itself as a look.
