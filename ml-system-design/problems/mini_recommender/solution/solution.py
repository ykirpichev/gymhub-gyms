def solve(user, items, creators, ages, seen, n_retrieve, w, n_final, max_per_creator):
    seen = set(seen)
    dots = {i: sum(a * b for a, b in zip(user, v)) for i, v in enumerate(items) if i not in seen}
    retrieved = sorted(dots, key=lambda i: (-dots[i], i))[:n_retrieve]
    score = {i: w[0] * dots[i] + w[1] / (1 + ages[i]) for i in retrieved}
    ranked = sorted(retrieved, key=lambda i: (-score[i], i))
    kept, per = [], {}
    for i in ranked:
        if len(kept) == n_final:
            break
        c = creators[i]
        if per.get(c, 0) >= max_per_creator:
            continue
        per[c] = per.get(c, 0) + 1
        kept.append(i)
    return kept
