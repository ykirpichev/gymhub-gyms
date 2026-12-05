def solve(vocab, prefixes, k):
    totals = {}
    for word, count in vocab:
        totals[word] = totals.get(word, 0) + count
    root = {"": []}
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
