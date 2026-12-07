# Find the second leader

Distributed systems are tested by recording what nodes did and checking invariants afterwards. Write the check the
simulator in this gym runs for **election safety**: at most one node is ever leader in a given term.

`events` is a list of `[time_ms, node, term, role]`, sorted by time, recording each moment a node's term or role
changed (`role` is `"follower"`, `"candidate"` or `"leader"`). Return the first violation as
`[time_ms, term, first_leader, second_leader]`: the time at which a **different** node became leader in a term that
already had a leader, the term, the node that was leader first and the new one. Return `None` if there is no
violation.

The same node being recorded as leader more than once in a term is not a violation. Leaders of different terms at the
same time are not a violation either: an old leader that has not yet heard about a newer term is expected.

Example: `solve([[0, 1, 1, "candidate"], [5, 1, 1, "leader"], [400, 2, 1, "leader"]])` → `[400, 1, 1, 2]`.
