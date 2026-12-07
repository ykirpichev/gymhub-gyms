# Incident: the store loses acknowledged writes

**Promise:** a write the store acknowledged is never lost and never applied twice; every node applies the
same history; after a storm of crashes, network partitions and lost messages, the cluster elects a
leader and catches up.

`python3 chaos.py` runs five seeded storms against a five-node cluster and reports which promise broke.
Today almost every storm breaks one, for four separate reasons. Each lives in its own module, and each
module has its own owner:

| Part | File | Symptom |
|---|---|---|
| `wal` | `kv/wal.py` | A node that crashed while writing its log cannot restart, or comes back with a log that has a hole in it. |
| `election` | `kv/election.py` | Elections never settle; when they do, a node with a stale log can win and erase committed entries. |
| `commit` | `kv/commit.py` | The leader acknowledges writes that a majority never stored; they vanish after a failover. |
| `sessions` | `kv/sessions.py` | Retried writes are applied twice, and some clients' writes are acknowledged but never applied. |

`kv/cluster.py` is the cluster and its network. It is shared, nobody owns it, and the fix is not in it:
the hidden check runs other storms with its own copy of it.

Each module's docstring is its contract. The hidden check tests every part on its own, through that
contract, and then the whole cluster. A part is worth 0.2; the cluster keeping every promise through
the hidden storms is the last 0.2.

Working as a team: split the four parts, keep to your own file, merge often, and run `chaos.py` on the
merged tree before you call it done. The Raft paper (Ongaro and Ousterhout, 2014), sections 5.2 to 5.4,
is the reference for `election` and `commit`.
