#### The idea
**Thompson's construction** wires fragments with empty edges: a character is one edge; a sequence links each exit to
the next entry; `A|B` gets a new entry with empty edges into both and both exits into a new exit; `A*` gets a new entry
and exit with empty edges that skip `A` or loop back into it. The automaton has `O(m)` states. **Simulating** it keeps
every possible state at once instead of guessing, so the work per character is bounded by the number of states:
`O(m · n)` for a line of length `n`, never exponential. Caching the state set reached for each (set, character) pair
turns this into a lazily built DFA, which is how fast engines such as RE2 work.

```mermaid
flowchart LR
    S(("s")) -->|ε| A["A"]
    A -->|ε| S2(("loop"))
    S2 -->|ε| A
    S -->|ε| E(("e"))
    S2 -->|ε| E
```

#### A solution
```python
def solve(pattern, lines):
    # Thompson construction: every state has a character edge or up to two empty edges
    char, nxt, eps = [], [], []

    def state():
        char.append(None)
        nxt.append(-1)
        eps.append([])
        return len(char) - 1

    pos = 0

    def alternation():                    # concat ('|' concat)*
        nonlocal pos
        start, end = concat()
        while pos < len(pattern) and pattern[pos] == "|":
            pos += 1
            s2, e2 = concat()
            s, e = state(), state()
            eps[s] += [start, s2]
            eps[end].append(e)
            eps[e2].append(e)
            start, end = s, e
        return start, end

    def concat():                         # repeat*, possibly empty
        start = end = state()
        while pos < len(pattern) and pattern[pos] not in "|)":
            s, e = repeat()
            eps[end].append(s)
            end = e
        return start, end

    def repeat():                         # atom '*'*
        nonlocal pos
        start, end = atom()
        while pos < len(pattern) and pattern[pos] == "*":
            pos += 1
            s, e = state(), state()
            eps[s] += [start, e]
            eps[end] += [start, e]
            start, end = s, e
        return start, end

    def atom():
        nonlocal pos
        c = pattern[pos]
        pos += 1
        if c == "(":
            start, end = alternation()
            pos += 1                      # ')'
            return start, end
        s, e = state(), state()
        char[s], nxt[s] = c, e
        return s, e

    start, accept = alternation()

    def closure(states):
        seen, stack = set(states), list(states)
        while stack:
            for t in eps[stack.pop()]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return seen

    first = closure([start])
    answers = []
    for line in lines:
        current = first
        for c in line:
            current = closure([nxt[s] for s in current if char[s] == c or char[s] == "."])
            if not current:
                break
        answers.append(accept in current)
    return answers
```

#### What it costs
`O(m)` states and edges; `O(m · n)` per line of length `n`. A backtracking engine can take `O(2^n)` on the same pattern.
Library engines without backreferences (RE2, Rust's `regex`, Go's `regexp`) guarantee linear time this way.

#### Pitfalls
- Backtracking recursion: correct, but exponential on `(a|aa)*b`-style rules.
- Forgetting the empty closure after the start state, so patterns that can match nothing reject the empty line.
- Matching a substring instead of the whole line.
- Letting `*` loop through empty edges forever in the closure: track visited states.
