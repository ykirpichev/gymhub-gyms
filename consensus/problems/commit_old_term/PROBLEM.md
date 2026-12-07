# Can the old entry be committed?

A 5-node cluster. The leader of term 4 has an entry from term 2 at index 3, and its `match_index` shows that 3 of the 5
nodes (itself included) have that entry. It has no entry from term 4 yet. Should it advance `commit_index` to 3?
