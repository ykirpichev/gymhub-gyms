# Elect a leader through faults

The starter is a leader election for a 5-node cluster that **almost** works. Fix it so the cluster elects a leader
quickly, replaces a lost leader, never has two leaders in one term, and does not flood the network.

#### Your class

```python
class Node:
    def __init__(self, node_id, peers, rng): ...  # peers: the other node ids; rng: a seeded random.Random
    def tick(self, now): ...                      # called every 10 ms
    def receive(self, now, src, msg): ...         # a message from node src
```

`now` is the simulated time in milliseconds. `tick` and `receive` return a list of `(peer, message)` pairs to send
(an empty list sends nothing). The simulator reads two attributes after every call: `term` (an int) and `role`
(`"follower"`, `"candidate"` or `"leader"`).

A message is a dict with a string `"type"` and an int `"term"`. You may add any other fields. The simulator only
inspects one message type: `{"type": "vote", "term": t, "granted": True}` is a granted vote, and a node may grant its
vote in a term to only one candidate. Use these four types:

| type | sent by | meaning |
|---|---|---|
| `request_vote` | a candidate | "vote for me in this term" |
| `vote` | any node | the answer, with `"granted": True` or `False` |
| `append` | the leader | heartbeat |
| `append_reply` | a follower | the answer to a heartbeat |

#### The network and the faults

Messages take 2 to 9 ms and 1% are lost (5% in the last run). Each of four runs injects one fault at t = 2 s:

1. the leader and one follower are cut off from the other three until t = 4 s;
2. the leader is frozen (not ticked, and loses its incoming messages) until t = 3.5 s;
3. one follower is cut off alone until t = 4 s;
4. the leader is cut off alone until t = 4 s, with 5% loss.

Each run lasts until 3 s after the fault ends.

#### The targets, on each run

- **Safety, at every step:** never two leaders in one term; never two granted votes from one node in one term;
  a node's term never goes down.
- **First leader** within 1,000 ms of the start.
- **Failover:** when the leader is cut off or frozen, the nodes it can no longer reach have a leader of a newer term
  within 1,500 ms.
- **Step down:** when the fault ends, the old leader stops being leader of its old term within 300 ms.
- **Settled:** from 1.5 s after the fault ends to the end, one leader, in one term.
- **Budget:** at most 250 messages per second across the cluster, averaged over the run.

The grader prints each run's measurements, for example
`{'first_leader_ms': 184, 'failover_ms': 201, 'stepdown_ms': 15, 'settled': True, 'messages_per_s': 171.4}`.
