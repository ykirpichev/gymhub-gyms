## Hint 1 (lead)

Three parts are exact (shard, optim, data): agents, with the docstring as the brief, in parallel. store is
the one to give a person, or to have a person review against RETENTION.md: it decides what other teams
lose. The system replay only runs after every part passes; it fails loudly when any interface is off.

## Hint 2 (shard)

The nominal slice size is ceil(total / world) rounded up to `align`, and the last ranks may be short or
empty. A reshard read is relative to the start of the old rank's slice, so compute the old slices with
the same function.

## Hint 3 (optim)

`step` counts updates already made, so the first update uses lr_at(0) = peak // warmup. Do the momentum
first, then the parameter, and build new lists: the job passes copies, the hidden check notices mutation.
Integer square root: `math.isqrt`.

## Hint 4 (data)

The shuffle is specified down to the generator: `random.shuffle` is not it. Slicing is round-major:
round a, rank r starts at (a * world + r) * micro. The same step on 2 or 6 ranks covers the same positions.

## Hint 5 (store)

Write every shard, then the manifest, then LATEST. A torn manifest is not JSON; a torn shard fails its
sha256. LATEST is a hint: the newest *valid* checkpoint wins. In gc, work out the keep set first (newest K
valid, milestones, PINNED, anything newer than the newest valid), then delete manifest first.
