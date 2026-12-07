## Hint 1 (lead)

The four parts are independent: each has its own file, contract and checks. Give each one an owner and
keep `chaos.py` as the team's integration test. `election` is worth doing first: until elections settle,
the other symptoms are hard to see.

## Hint 2 (wal)

A log is ordered: once one record is torn or fails its CRC, nothing after it can be trusted, even if it
looks fine. Stop there. And a crash can cut the tail anywhere, even inside the 8-byte header.

## Hint 3 (election)

"At least as up to date" compares the last entry's term first and the length only on a tie. And seeing a
newer term means you have not voted in it yet.

## Hint 4 (commit)

Five nodes need three copies, four nodes need three too. Then read Raft's Figure 8: a leader only counts
replicas for entries of its own term.

## Hint 5 (sessions)

Remember the last sequence number and reply per client, not per sequence number. A retry of the last
operation gets the remembered reply; anything older is a stale duplicate.
