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
