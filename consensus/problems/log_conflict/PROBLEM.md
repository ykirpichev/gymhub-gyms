# A conflicting entry

The leader of term 5 has log `[1, 1, 2, 4, 5]` (the term of each entry, index 1 first). A follower has
`[1, 1, 2, 2, 2, 3]`. The leader sends `prev_index = 3`, `prev_term = 2`, with entries at indexes 4 and 5 (terms 4 and
5). What is the follower's log afterwards?
