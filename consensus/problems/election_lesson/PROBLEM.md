# Lesson: elections in Raft

Every node is a **follower**, a **candidate** or a **leader**.

```mermaid
stateDiagram-v2
  [*] --> Follower
  Follower --> Candidate: election timeout, no heartbeat heard
  Candidate --> Candidate: timeout again (split vote), next term
  Candidate --> Leader: votes from a majority
  Candidate --> Follower: sees a leader or a higher term
  Leader --> Follower: sees a higher term
```

##### Heartbeats and the election timeout

A leader sends a heartbeat (an empty `append` message) to every follower at a fixed interval, say every 50 ms. A
follower that hears nothing from a current leader for its **election timeout** assumes the leader is gone. It
increments its term, becomes a candidate, votes for itself and asks every other node for a vote.

The timeout is **random**, freshly drawn each time, for example between 150 and 300 ms. With a fixed timeout, all
followers notice the leader's death at the same moment, all become candidates, all vote for themselves, nobody gets
a majority, and they time out again together, forever. Randomness makes one node usually start first and win before
the others wake up. The rule of thumb: heartbeat interval much less than the election timeout, which is much less
than the mean time between failures.

##### One vote per term

A node votes for at most **one** candidate per term, the first that asks (in the next track, only if that
candidate's log is at least as up to date). It remembers `voted_for` until its term changes. That rule alone gives
election safety: two candidates in the same term would each need a majority, and two majorities share a node that
would have had to vote twice.

A candidate becomes leader when it holds votes from a majority **counting itself**: 3 of 5. It then sends heartbeats at
once, so the other candidates and followers learn about it before their own timeouts fire.

##### The term rules, applied

- Any message with a higher term: adopt the term, become a follower, forget your vote.
- A vote request from a lower term: reply "not granted", with your term, so the candidate learns it is stale.
- A heartbeat from the current term: you have a leader; reset your timeout (a candidate in that term gives up).
- A reply carrying a higher term: you are stale; step down.

##### Costs

Each heartbeat round costs a message to every follower and a reply from each. With 5 nodes and a 50 ms interval that is
`4 × 20 × 2 = 160` messages per second at rest. Heartbeating on every 10 ms tick would be 800: correct, and a waste of
the network. Elections cost one round of vote requests and replies.
