def solve(n_tokens, size, overlap):
    out = []
    start = 0
    step = size - overlap
    while start < n_tokens:
        end = min(start + size, n_tokens)
        out.append([start, end])
        if end == n_tokens:
            break
        start += step
    return out
