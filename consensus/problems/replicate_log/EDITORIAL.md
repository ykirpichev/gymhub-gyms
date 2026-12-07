#### The four bugs
1. **Committing an old term's entry by counting.** The starter's leader commits any index stored on a majority. The
   checker stops it at the first election, when a new leader counts the previous leader's entries. Count only entries
   from your own term; the earlier ones commit with them.
2. **No consistency check.** The starter's follower overwrites everything after `prev_index` with whatever arrives,
   without checking `prev_term`. After a partition heals, the old leader's uncommitted entries and the new leader's
   committed ones collide, and a late, reordered message can cut entries off. Check `prev_term`, delete only from the
   first real conflict, and append what is missing.
3. **No back-off.** When a follower rejects, the starter's leader resends the same `append`, forever. Move `next_index`
   back; the follower's reply can carry its log length as a hint, so a follower 100 entries behind catches up in one
   round trip instead of 100.
4. **No election restriction.** The starter grants votes without comparing logs. In run 1, a node that missed the
   entries committed during the partition can win and overwrite them. Compare `(last_term, last_index)`.

#### Why the follower takes `min(commit, match)`
A follower only knows that its log matches the leader's up to the end of the entries it just accepted. Entries beyond
that may be stale ones from an old leader, so it must not mark them committed even if the leader's commit index is
higher.

#### What this leaves out
Real Raft also persists `term`, `voted_for` and the log before answering, compacts the log into snapshots, changes
membership one node at a time (or with joint consensus), and serves reads only after confirming leadership. A client
retries a lost command with the same id, and the state machine drops duplicates. Each is a short extension of this
node.
