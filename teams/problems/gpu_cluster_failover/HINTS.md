## Hint 1 (lead)

node and quota are exact: agents, in parallel. lease is ten lines but it is where the incident came from:
have a person review it. placement is a policy reading with worked examples: a person owns or approves
it. The cluster run only happens once all four pass, and it is unforgiving about interfaces.

## Hint 2 (lease)

Read once, decide, compare-and-set on the version you read; if the cas loses, you are not leader. A lease
that has expired is taken over with a new token, even by its own holder: commands sent under the old
token may still be in flight. Stop acting `skew` ticks before expiry, because the other replica's clock
may be ahead.

## Hint 3 (node)

The highest token seen only grows, and it grows even when the command then fails. Check everything about
a bind before you change anything. A retry of the same bind is "ok"; a bind of other GPUs for a job that
already holds some is "bad".

## Hint 4 (placement)

Aligned blocks, then best fit (fewest free GPUs), then keep buddies whole (the other half of the
next-larger aligned block). Multi-machine jobs: whole machines, one rack, the fullest rack that fits.
Work the four examples in PLACEMENT.md first.

## Hint 5 (quota)

Only a team under its guarantee (counting the new job) may preempt anyone, and never so a victim's team
drops below its own guarantee. Recompute usage after each victim: the most-over team can change.
