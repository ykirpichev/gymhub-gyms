# Hints for Scanning output against a blocklist (Aho-Corasick)

## Hint 1

Build a trie: a list of dicts `goto[node][char] -> node`, root 0. Remember `end[i]` = the node where pattern `i` ends; duplicates share a node.

## Hint 2

Failure links by BFS: children of the root fail to the root. For a node `u` with child `v` on letter `c`, follow `f = fail[u]` until `f` has a child on `c` (or `f` is the root without one); `fail[v]` is that child, or the root. BFS order guarantees `fail[u]` is already known.

## Hint 3

Scan: from the current node, while it has no edge on the next letter and is not the root, go to its failure link; then take the edge if there is one. Add 1 to `hits[node]`. At the end, go through nodes in **reverse BFS order** and add `hits[v]` to `hits[fail[v]]`: a visit to `v` is also an occurrence of every pattern that is a suffix of `v`'s string. The answer for pattern `i` is `hits[end[i]]`.
