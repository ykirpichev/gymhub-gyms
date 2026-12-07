## Hint 1

Run the starter and read the first failure. Then look at how a node decides to grant its vote: what stops it from
granting two candidates in the same term?

## Hint 2

With the vote fixed, nobody may win at all. When does each node's election timeout fire, and is that the same for
everyone?

## Hint 3

The starter's leader ignores heartbeats and replies once it leads. What should happen when any message carries a
higher term?

## Hint 4

Count what a leader sends per second when it heartbeats on every tick.

## Hint 5

The general rule, applied first thing in `receive`: if `msg["term"] > self.term`, adopt the term, become a
follower and forget your vote.
