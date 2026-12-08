## Hint 1 (lead)

Five files, five contracts, one engine. blocks, prefix, spec and stream are exact and testable alone:
hand them out in parallel (agents do well with a docstring as the brief). The scheduler is a policy
reading: give it to a person, or have a person review it line by line against POLICY.md's worked
examples. Run `python3 check.py <part>` per part, and the system runs only after all parts pass.

## Hint 2 (blocks)

"Lowest-numbered free block" makes block ids deterministic: a free list used as a stack hands out the
most recently freed block. `writable` is copy-on-write: the caller gives up its reference to the old
block, or that block can never be freed.

## Hint 3 (prefix)

A block's key must include everything before it, so equal blocks after different starts never share KV:
hash the parent key in. Never match the whole prompt: the model needs at least one token to compute the
next one. The cache holds its own reference; evict only blocks nobody else holds, and only leaves.

## Hint 4 (spec)

Accept draft token x with probability min(1, p(x)/q(x)); compare with integers (`num * q[x] * P < den *
p[x] * Q`). On rejection, sample from max(0, p - q), normalised: that is what keeps the output
distributed exactly as the target. If every draft token is accepted, the target's next row gives one more
token for free.

## Hint 5 (stream)

`codecs.getincrementaldecoder("utf-8")(errors="replace")` holds back an incomplete character for you.
Stop strings can span tokens: keep the unsent tail that could still become a stop string, and look for
stops in everything not yet sent.

## Hint 6 (scheduler)

Work POLICY.md's three examples by hand first. Victim order is batch first, then most recently admitted.
The queue never skips. Rescue only for requests that are interactive by tier, and only if preempting
every running batch request would be enough.
