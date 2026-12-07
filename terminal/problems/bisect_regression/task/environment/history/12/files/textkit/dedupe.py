from textkit.normalize import normalize


def dedupe(lines):
    """Keep the first line of each normalized key (textkit.normalize), in input order."""
    seen = set()
    out = []
    for line in lines:
        key = normalize(line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out
