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

<details><summary>The same in C++</summary>

```cpp
#include <string>
#include <vector>
using namespace std;

// Thompson NFA from a recursive-descent parse, simulated with a set of states per character.
struct Nfa {
    vector<char> chr;               // 0: no character edge
    vector<int> next;
    vector<vector<int>> eps;
    string p;
    size_t pos = 0;

    int state() {
        chr.push_back(0), next.push_back(-1), eps.push_back({});
        return chr.size() - 1;
    }
    pair<int, int> alternation() {
        auto [start, end] = concat();
        while (pos < p.size() && p[pos] == '|') {
            ++pos;
            auto [s2, e2] = concat();
            int s = state(), e = state();
            eps[s] = {start, s2};
            eps[end].push_back(e), eps[e2].push_back(e);
            start = s, end = e;
        }
        return {start, end};
    }
    pair<int, int> concat() {
        int start = state(), end = start;
        while (pos < p.size() && p[pos] != '|' && p[pos] != ')') {
            auto [s, e] = repeat();
            eps[end].push_back(s);
            end = e;
        }
        return {start, end};
    }
    pair<int, int> repeat() {
        auto [start, end] = atom();
        while (pos < p.size() && p[pos] == '*') {
            ++pos;
            int s = state(), e = state();
            eps[s] = {start, e};
            eps[end].push_back(start), eps[end].push_back(e);
            start = s, end = e;
        }
        return {start, end};
    }
    pair<int, int> atom() {
        char c = p[pos++];
        if (c == '(') {
            auto fragment = alternation();
            ++pos;
            return fragment;
        }
        int s = state(), e = state();
        chr[s] = c, next[s] = e;
        return {s, e};
    }
    // add s and everything reachable by empty edges to `set`
    void add(int s, vector<int>& set, vector<int>& mark, int stamp) const {
        vector<int> stack = {s};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            if (mark[u] == stamp) continue;
            mark[u] = stamp;
            set.push_back(u);
            for (int v : eps[u]) stack.push_back(v);
        }
    }
};

vector<bool> solve(string& pattern, vector<string>& lines) {
    Nfa nfa;
    nfa.p = pattern;
    auto [start, accept] = nfa.alternation();
    vector<int> mark(nfa.chr.size(), -1);
    int stamp = 0;
    vector<bool> out;
    for (auto& line : lines) {
        vector<int> current, following;
        nfa.add(start, current, mark, ++stamp);
        for (char c : line) {
            following.clear();
            ++stamp;
            for (int s : current)
                if (nfa.chr[s] && (nfa.chr[s] == c || nfa.chr[s] == '.')) nfa.add(nfa.next[s], following, mark, stamp);
            swap(current, following);
            if (current.empty()) break;
        }
        bool ok = false;
        for (int s : current) ok |= s == accept;
        out.push_back(ok);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Thompson NFA from a recursive-descent parse, simulated with a set of states per character.
struct Nfa {
    chr: Vec<u8>, // 0: no character edge
    next: Vec<usize>,
    eps: Vec<Vec<usize>>,
    p: Vec<u8>,
    pos: usize,
}

impl Nfa {
    fn state(&mut self) -> usize {
        self.chr.push(0);
        self.next.push(usize::MAX);
        self.eps.push(Vec::new());
        self.chr.len() - 1
    }
    fn peek(&self) -> Option<u8> {
        self.p.get(self.pos).copied()
    }
    fn alternation(&mut self) -> (usize, usize) {
        let (mut start, mut end) = self.concat();
        while self.peek() == Some(b'|') {
            self.pos += 1;
            let (s2, e2) = self.concat();
            let s = self.state();
            let e = self.state();
            self.eps[s] = vec![start, s2];
            self.eps[end].push(e);
            self.eps[e2].push(e);
            start = s;
            end = e;
        }
        (start, end)
    }
    fn concat(&mut self) -> (usize, usize) {
        let start = self.state();
        let mut end = start;
        while let Some(c) = self.peek() {
            if c == b'|' || c == b')' {
                break;
            }
            let (s, e) = self.repeat();
            self.eps[end].push(s);
            end = e;
        }
        (start, end)
    }
    fn repeat(&mut self) -> (usize, usize) {
        let (mut start, mut end) = self.atom();
        while self.peek() == Some(b'*') {
            self.pos += 1;
            let s = self.state();
            let e = self.state();
            self.eps[s] = vec![start, e];
            self.eps[end].push(start);
            self.eps[end].push(e);
            start = s;
            end = e;
        }
        (start, end)
    }
    fn atom(&mut self) -> (usize, usize) {
        let c = self.p[self.pos];
        self.pos += 1;
        if c == b'(' {
            let fragment = self.alternation();
            self.pos += 1;
            return fragment;
        }
        let s = self.state();
        let e = self.state();
        self.chr[s] = c;
        self.next[s] = e;
        (s, e)
    }
    fn add(&self, s: usize, set: &mut Vec<usize>, mark: &mut [usize], stamp: usize) {
        let mut stack = vec![s];
        while let Some(u) = stack.pop() {
            if mark[u] == stamp {
                continue;
            }
            mark[u] = stamp;
            set.push(u);
            stack.extend_from_slice(&self.eps[u]);
        }
    }
}

pub fn solve(pattern: String, lines: Vec<String>) -> Vec<bool> {
    let mut nfa = Nfa { chr: Vec::new(), next: Vec::new(), eps: Vec::new(), p: pattern.into_bytes(), pos: 0 };
    let (start, accept) = nfa.alternation();
    let mut mark = vec![0usize; nfa.chr.len()];
    let mut stamp = 0;
    let mut out = Vec::with_capacity(lines.len());
    for line in &lines {
        let mut current = Vec::new();
        let mut following = Vec::new();
        stamp += 1;
        nfa.add(start, &mut current, &mut mark, stamp);
        for &c in line.as_bytes() {
            following.clear();
            stamp += 1;
            for &s in &current {
                let sc = nfa.chr[s];
                if sc != 0 && (sc == c || sc == b'.') {
                    nfa.add(nfa.next[s], &mut following, &mut mark, stamp);
                }
            }
            std::mem::swap(&mut current, &mut following);
            if current.is_empty() {
                break;
            }
        }
        out.push(current.contains(&accept));
    }
    out
}
```

</details>

#### What it costs
`O(m)` states and edges; `O(m · n)` per line of length `n`. A backtracking engine can take `O(2^n)` on the same pattern.
Library engines without backreferences (RE2, Rust's `regex`, Go's `regexp`) guarantee linear time this way.

#### Pitfalls
- Backtracking recursion: correct, but exponential on `(a|aa)*b`-style rules.
- Forgetting the empty closure after the start state, so patterns that can match nothing reject the empty line.
- Matching a substring instead of the whole line.
- Letting `*` loop through empty edges forever in the closure: track visited states.
