# Lesson: agreeing while things break

A replicated service runs the same state machine on several machines so that it survives losing some of them. The
hard part is not copying data. It is making every replica apply **the same commands in the same order**, while
messages are late, lost or duplicated, and while machines stop and come back. That is the consensus problem.

##### What the network and the machines do

This gym assumes **crash faults**, not malice: a node runs your code correctly, but it can stop, and the network can
misbehave.

| Fault | What you observe | What it breaks if you are careless |
|---|---|---|
| Message loss | A request or reply never arrives | Waiting forever for an answer |
| Delay and reordering | An old message arrives after a newer one | Acting on stale information |
| Partition | Two groups of nodes cannot reach each other, but each group works | Both sides acting as if they were in charge |
| Process pause (GC, VM freeze, swapped out) | A node stops for seconds, then continues as if no time passed | A leader that does not know it was replaced |
| Crash and restart | A node loses its memory but keeps its disk | Forgetting a promise (a vote) made before the crash |

A pause looks exactly like a partition to everyone else, and to the paused node it looks like nothing at all. No
timeout can tell "slow" from "dead", which is why these protocols never rely on one for **safety**, only for
**liveness**.

##### Safety and liveness

- **Safety:** nothing bad ever happens. Two leaders never act in the same term; two replicas never commit different
  commands at the same position. Safety must hold under every fault, at every instant.
- **Liveness:** something good eventually happens. A leader is elected; a command commits. Liveness is only promised
  when the network behaves well enough for long enough (when a majority can talk).

The FLP result says no deterministic protocol can guarantee both in a fully asynchronous network with even one
crash. Practical protocols choose: always safe, live when timing is good.

##### Majorities

With `n` nodes, a **quorum** is any group of more than `n / 2` of them. Any two quorums share at least one node.
That single shared node is how information survives: if a majority stored a command, any future majority includes
someone who has it; if a majority voted for a leader in some term, no other candidate can also collect a majority in
that term.

A cluster of `2f + 1` nodes keeps working with `f` of them down: 3 nodes survive 1 failure, 5 survive 2. An even
size buys nothing: 4 nodes need 3 for a majority, so they also survive only 1.

```mermaid
flowchart LR
  subgraph A[Majority that elected the leader]
    n1((n1)) --- n2((n2)) --- n3((n3))
  end
  subgraph B[Majority that stored entry 7]
    n3b((n3)) --- n4((n4)) --- n5((n5))
  end
  n3 -.same node.- n3b
```

##### Terms: a logical clock for leadership

Time on different machines cannot be compared reliably, so Raft numbers leadership periods instead. A **term** is an
integer that only grows. Each term has at most one leader. Every message carries the sender's term, and two rules do
most of the work:

- A node that sees a **higher** term than its own adopts it at once and becomes a follower.
- A node **rejects** any request from a lower term: it comes from a leader or candidate that has been replaced.

So a leader frozen by a long pause comes back, sends a heartbeat with its old term, receives a reply with a higher
term, and steps down. Nothing it does in the meantime can be accepted.

##### How the big exercises are graded

The simulator runs five copies of your `Node` class. It ticks each node every 10 ms and delivers messages after 2 to 9
ms, losing 1% to 5% of them, so messages can overtake each other. A fault is injected partway through: the leader is
cut off (alone or with one follower), one follower is cut off, or the leader is frozen. After every step the
simulator checks the safety rules: one leader per term, one vote per node per term, terms never go down, and, in the
last track, committed log entries never change. The first violation stops the run and is reported with the simulated
time and the nodes involved. Then it checks liveness: how fast a new leader appears and whether the cluster settles.
