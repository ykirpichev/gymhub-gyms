def solve(seqs: list[list[int]], pad: int) -> list[list[list[int]] | list[int]]:
    max_len = max((len(s) for s in seqs), default=0)
    batch = [list(s) + [pad] * (max_len - len(s)) for s in seqs]
    lengths = [len(s) for s in seqs]
    mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
    return [batch, lengths, mask]
