from collections import defaultdict


def solve(train, labels, folds, new, m):
    category = defaultdict(lambda: [0, 0])               # category -> [sum, count]
    fold = defaultdict(lambda: [0, 0])
    both = defaultdict(lambda: [0, 0])
    for c, y, f in zip(train, labels, folds):
        for cell in (category[c], fold[f], both[f, c]):
            cell[0] += y
            cell[1] += 1
    all_sum, all_count = sum(labels), len(labels)

    def encode(total, count, prior):
        return (total + m * prior) / (count + m) if count else prior

    out = []
    for c, f in zip(train, folds):
        prior = (all_sum - fold[f][0]) / (all_count - fold[f][1])
        out.append(encode(category[c][0] - both[f, c][0], category[c][1] - both[f, c][1], prior))
    overall = all_sum / all_count
    return [out, [encode(*category.get(c, (0, 0)), overall) for c in new]]
