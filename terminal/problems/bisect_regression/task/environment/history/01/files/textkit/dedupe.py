from textkit.normalize import normalize


def dedupe(lines):
    seen = set()
    out = []
    for line in lines:
        key = normalize(line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out
