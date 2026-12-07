# Replicate the log

The starter is a Raft node with a working election and a log replication that **loses committed data** under faults.
Fix it so that every committed command stays committed and identical on every node, and the cluster catches up after
every fault.

#### Your class

The same `Node` as in the election exercise, plus a log:

```python
class Node:
    def __init__(self, node_id, peers, rng): ...
    def tick(self, now): ...
    def receive(self, now, src, msg): ...
    def submit(self, now, command): ...   # a client command; only called on the current leader
```

The simulator reads `term`, `role`, `log` (a list of `[term, command]` entries, index 1 first) and `commit_index` (the
number of entries known to be committed: `log[:commit_index]`). Each method returns a list of `(peer, message)` pairs.

#### The run

Clients send a new command every 20 ms from t = 0.5 s to t = 7.5 s, always to the leader with the highest term that is
not frozen. Messages take 2 to 9 ms and 1% are lost. Each run lasts 9 s and injects faults:

1. the leader and one follower are cut off from t = 2.5 s to 4.5 s;
2. one follower is cut off alone from t = 2 s to 4.5 s;
3. the leader is frozen from t = 2.5 s to 4 s;
4. one follower is cut off from 1.5 s to 3 s, then the leader alone from 3.5 s to 5 s.

#### What is checked

At every step (the first violation stops the run):

- one leader per term, one granted vote per node per term, terms never go down;
- `commit_index` never goes down and never exceeds the log's length;
- **committed entries never change**: once any node commits an entry at an index, every node's committed prefix
  agrees with it;
- a leader only appends to its log during its term;
- a leader raises its `commit_index` only to an entry of its own term.

At the end (1.5 s after the last command):

- all five logs are identical and fully committed;
- no command is committed twice;
- at least 95% of the commands sent while the cluster was healthy are committed (commands sent from 100 ms before a
  fault until 700 ms after it ends may be lost: the client would retry them).
