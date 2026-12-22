#### Approach

Lift the automaton from characters to tokens: `after[state][token]` is the state reached by the whole token. From here on, decoding is a walk on a graph whose edges are tokens.

Legality alone is not enough. A greedy walk can enter a state that never accepts, or wander until the budget is gone and return half a JSON object. A backwards breadth-first search from the accepting states gives the fewest tokens needed to finish from every state. Comparing it with the steps left removes both kinds of dead end.

The first check on `start` guarantees that at least one token is allowed at every step: the one on a shortest path. No fallback is needed.

#### A solution

```python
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
```

#### What it costs

The table costs `O(states · characters in the vocabulary)`, once. The search is linear in the table. Each step scans the tokens allowed in one state.

#### Pitfalls

- Checking only a token's first character.
- Allowing the empty string. It is legal in every state and lets the model spend steps without moving.
- Allowing `eos` because its text happens to be legal, or treating it as text.
- Measuring the distance to the end in characters. A token may cover several.

#### Follow-up answers

- **Large vocabularies.** Per grammar: a bitmask of legal tokens for each state, built by walking a trie of the vocabulary so shared prefixes are walked once. Per step: look up the mask and apply it to the logits on the GPU. Cache grammars, since the same schema arrives many times.
- **Nesting.** Matching brackets at any depth needs a stack, so engines use a pushdown automaton. Masks can still be cached for tokens whose legality does not depend on the stack, which is most of them.
- **Quality.** The mask can force a token boundary the model would not have used, or cut off reasoning it wanted to write first. Leave a free-text field before the answer, allow optional whitespace, and describe the schema in the prompt too.
