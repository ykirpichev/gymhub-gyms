def solve(
    edges: list[tuple[int, str, int]],
    start: int,
    accept: list[int],
    vocab: list[str],
    eos: int,
    logits: list[list[float]],
) -> list[int]:
    """Return the greedy token ids, ending in eos, that spell a string the automaton accepts."""
    raise NotImplementedError
