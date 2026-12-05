#### The idea
Precompute every possible answer. The only prefixes that can match anything are the trie's nodes, and each node's answer is the top `k` of the words below it. Inserting words in final ranking order makes each node's list fill up with exactly the right words, so no sorting happens per node and no work happens per query beyond the walk.

#### A solution
```python
def solve(vocab, prefixes, k):
    totals = {}
    for word, count in vocab:
        totals[word] = totals.get(word, 0) + count
    root = {"": []}                      # key "" holds the node's top-k; other keys are letters
    for word in sorted(totals, key=lambda w: (-totals[w], w)):
        node = root
        if len(node[""]) < k:
            node[""].append(word)
        for ch in word:
            node = node.setdefault(ch, {"": []})
            if len(node[""]) < k:
                node[""].append(word)
    out = []
    for prefix in prefixes:
        node = root
        for ch in prefix:
            node = node.get(ch)
            if node is None:
                break
        out.append(list(node[""]) if node is not None else [])
    return out
```

#### What it costs
Building costs `O(V log V)` for the sort plus `O(L)` for the inserts, where `L` is the total length of the words. Memory is `O(L * k)` in the worst case. A query costs `O(len(prefix) + k)`. Real autocomplete systems add a lot on top (personalization, recency decay, fuzzy matching), but the serving shape is the same: precompute a small candidate list per prefix offline and make the query path a lookup.

#### Pitfalls
- Forgetting the root: the empty prefix must return the global top `k`.
- Not adding up repeated words, so the same word appears twice in one list.
- Sorting each node's full word list at query time: correct, but `O(V)` per query in the worst case.
