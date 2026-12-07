from textkit.normalize import normalize


def dedupe(lines, stats=None):
    """Keep the first line of each normalized key (textkit.normalize), in input order.

    If `stats` is a dict, it is filled with {key: number of lines with that key} for every key
    that occurred more than once (for the cleaning report).
    """
    kept = []  # keys in first-seen order
    out = []
    for line in lines:
        key = normalize(line)
        if key in kept:
            if stats is not None:
                stats[key] = stats.get(key, 1) + 1
            continue
        kept.append(key)
        out.append(line)
    return out
