# Lesson: the replicated log

Clients send commands to the leader. The leader appends each to its **log** as an entry `[term, command]`, and sends
the new entries to the followers in its `append` messages. An entry is **committed** once the leader knows it is stored
on a majority. Committed entries are applied to the state machine in order, and are never undone.

##### Log matching

Every `append` message carries the index and term of the entry just before the new ones: `prev_index` and
`prev_term`. The follower accepts only if its own log has an entry with that term at that index. Otherwise it
answers `success: False`, and the leader retries with an earlier `prev_index`, until it finds the point where the two
logs agree. From there the follower deletes any **conflicting** entries (same index, different term) and appends the
leader's.

Because of this check, by induction: if two logs have an entry with the same index and term, the logs are identical
up to that index. A follower never accepts an entry without agreeing on everything before it.

```mermaid
flowchart LR
  L["leader:   1:t1  2:t1  3:t2  4:t3  5:t3"]
  F["follower: 1:t1  2:t1  3:t2  4:t2"]
  F -- "prev 4, term t3? no" --> L
  F -- "prev 3, term t2? yes: delete 4, append 4 and 5" --> L
```

The leader keeps, for every follower, `next_index` (what to send next) and `match_index` (how much it knows the
follower has). Going back one entry per round trip is slow for a follower that is far behind, so a common trick is for
the follower to reply with a hint, such as its log length, and the leader to jump straight there.

##### Committing

The leader advances its `commit_index` to `c` when a majority (counting itself) has `match_index >= c` **and the
entry at `c` is from the leader's current term**. Followers learn the commit index from the leader's `commit` field
and set their own to `min(commit, the last index they just matched)`.

The current-term condition matters. An entry from an older term can be on a majority and still be overwritten: the
leader that wrote it may have been replaced by a node that never had it, which can win elections while the entry
is only on a minority of the *current* voters. Raft's Figure 8 shows the exact sequence. Counting only current-term
entries, and committing the older ones indirectly when a newer entry commits, closes that hole. A new leader appends a
no-op entry at the start of its term so that it can commit quickly even without client traffic.

##### The election restriction

A node grants its vote only to a candidate whose log is **at least as up to date** as its own: the candidate's last
entry has a higher term, or the same term and an index at least as large. Every committed entry is on a majority, and
the candidate needs a majority of votes, so at least one voter has that entry and refuses a candidate without it. So
every leader already holds every committed entry, and it never has to fetch any.

##### Linearizability

What do clients see? A store is **linearizable** if every operation appears to take effect at a single instant
between its request and its response, and the result is what a single copy would give in that order. If a write
finished before a read started, the read must see it (or something newer). Concurrent operations may take effect in
either order.

You cannot check that by looking at one replica. You record each client operation with its start and end times, and
search for an order that respects real time and the register's behaviour. If none exists, someone saw something
impossible: a stale read from a deposed leader, a lost write, a value flipping back.
