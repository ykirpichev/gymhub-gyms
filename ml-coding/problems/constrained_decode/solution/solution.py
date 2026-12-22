from collections import defaultdict, deque


def solve(
    edges: list[tuple[int, str, int]],
    start: int,
    accept: list[int],
    vocab: list[str],
    eos: int,
    logits: list[list[float]],
) -> list[int]:
    step = {(state, char): target for state, char, target in edges}
    states = {start, *accept, *(e[0] for e in edges), *(e[2] for e in edges)}

    def walk(state: int, text: str) -> int | None:
        for char in text:
            if (state, char) not in step:
                return None
            state = step[state, char]
        return state

    after: dict[int, dict[int, int]] = {s: {} for s in states}  # state -> token -> next state
    before: dict[int, set[int]] = defaultdict(set)
    for state in states:
        for token, text in enumerate(vocab):
            target = walk(state, text) if text and token != eos else None
            if target is not None:
                after[state][token] = target
                before[target].add(state)

    # Fewest tokens to finish, counting eos: search backwards from the accepting states.
    needed = {state: 1 for state in accept}
    queue = deque(needed)
    while queue:
        target = queue.popleft()
        for state in before[target]:
            if state not in needed:
                needed[state] = needed[target] + 1
                queue.append(state)

    never = len(logits) + 1
    if needed.get(start, never) > len(logits):
        raise ValueError("no output fits in the available steps")
    state, chosen = start, []
    for t, row in enumerate(logits):
        left = len(logits) - t - 1
        allowed = [token for token, target in after[state].items() if needed.get(target, never) <= left]
        if state in accept:
            allowed.append(eos)
        token = min(allowed, key=lambda i: (-row[i], i))
        chosen.append(token)
        if token == eos:
            break
        state = after[state][token]
    return chosen
