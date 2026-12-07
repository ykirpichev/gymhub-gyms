#### The four bugs
1. **Two votes in one term.** The starter grants every request whose term is at least its own, so a node asked by two
   candidates of term 1 votes for both, and both can win. Keep `voted_for`, reset it only when the term changes, and
   grant only if it is empty or already the same candidate.
2. **Split votes forever.** Every node times out at exactly 150 ms, so all of them become candidates together and keep
   their own vote. Draw a fresh random timeout, 150 to 300 ms, whenever you reset the timer.
3. **A leader that never steps down.** The starter's leader ignores heartbeats and replies, so after the partition
   heals it keeps leading its old term next to the new leader. Apply the higher-term rule to every message, before
   anything else.
4. **Heartbeats on every tick.** 4 peers × 100 ticks per second × 2 (with replies) is 800 messages per second. Send
   heartbeats every 50 ms.

#### Why the timer resets only on some messages
A follower resets its election timer when it hears a heartbeat from the current leader or grants a vote, not on every
message. If any message reset it, a candidate that keeps losing could keep everyone else from ever starting their own
election.

#### The follower cut off alone
In run 3 the isolated follower times out again and again, raising its term each time. When it rejoins, its higher term
makes the leader step down, and the cluster holds one unnecessary election. That is allowed here (the grader only asks
the cluster to settle). Real implementations add **PreVote**: a node first asks whether it *could* win before it
increments its term, and peers that hear from a live leader say no.

#### Pitfalls
- Counting votes from replies of an older term.
- Forgetting that a candidate votes for itself: 2 granted replies plus its own vote is the majority of 5.
- Not sending a heartbeat right after winning, so a second candidate times out and starts another term.
