pub enum Op {
    Insert(usize, i64),
    Erase(usize),
    Reverse(usize, usize),
    Sum(usize, usize),
}

// An implicit treap: the key of a node is its position (the size of what is left of it), so
// split(t, k) cuts the sequence after k items. Reversal is a lazy flag swapped into children.
// Node 0 is the empty tree.
struct Treap {
    l: Vec<usize>,
    r: Vec<usize>,
    size: Vec<usize>,
    prio: Vec<u64>,
    val: Vec<i64>,
    sum: Vec<i64>,
    flip: Vec<bool>,
    seed: u64,
}

impl Treap {
    fn new() -> Self {
        Treap { l: vec![0], r: vec![0], size: vec![0], prio: vec![0], val: vec![0], sum: vec![0], flip: vec![false], seed: 88172645463325252 }
    }

    fn make(&mut self, v: i64) -> usize {
        // xorshift64 for priorities
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.l.push(0);
        self.r.push(0);
        self.size.push(1);
        self.prio.push(self.seed);
        self.val.push(v);
        self.sum.push(v);
        self.flip.push(false);
        self.val.len() - 1
    }

    fn pull(&mut self, t: usize) {
        self.size[t] = 1 + self.size[self.l[t]] + self.size[self.r[t]];
        self.sum[t] = self.val[t] + self.sum[self.l[t]] + self.sum[self.r[t]];
    }

    fn push(&mut self, t: usize) {
        if t != 0 && self.flip[t] {
            let (a, b) = (self.l[t], self.r[t]);
            self.l[t] = b;
            self.r[t] = a;
            if a != 0 { self.flip[a] ^= true; }
            if b != 0 { self.flip[b] ^= true; }
            self.flip[t] = false;
        }
    }

    // (first k items, the rest)
    fn split(&mut self, t: usize, k: usize) -> (usize, usize) {
        if t == 0 {
            return (0, 0);
        }
        self.push(t);
        let left_size = self.size[self.l[t]];
        if left_size >= k {
            let (a, b) = self.split(self.l[t], k);
            self.l[t] = b;
            self.pull(t);
            (a, t)
        } else {
            let (a, b) = self.split(self.r[t], k - left_size - 1);
            self.r[t] = a;
            self.pull(t);
            (t, b)
        }
    }

    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == 0 || b == 0 {
            return a + b;
        }
        if self.prio[a] > self.prio[b] {
            self.push(a);
            let m = self.merge(self.r[a], b);
            self.r[a] = m;
            self.pull(a);
            a
        } else {
            self.push(b);
            let m = self.merge(a, self.l[b]);
            self.l[b] = m;
            self.pull(b);
            b
        }
    }
}

pub fn solve(tokens: Vec<i64>, ops: Vec<Op>) -> Vec<i64> {
    let mut tr = Treap::new();
    let mut root = 0;
    for v in tokens {
        let node = tr.make(v);
        root = tr.merge(root, node);
    }
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Insert(pos, v) => {
                let (a, b) = tr.split(root, pos);
                let node = tr.make(v);
                let left = tr.merge(a, node);
                root = tr.merge(left, b);
            }
            Op::Erase(pos) => {
                let (a, rest) = tr.split(root, pos);
                let (_, b) = tr.split(rest, 1);
                root = tr.merge(a, b);
            }
            Op::Reverse(l, r) | Op::Sum(l, r) => {
                let (a, rest) = tr.split(root, l);
                let (mid, b) = tr.split(rest, r - l + 1);
                if let Op::Reverse(..) = op {
                    tr.flip[mid] ^= true;
                } else {
                    out.push(tr.sum[mid]);
                }
                let left = tr.merge(a, mid);
                root = tr.merge(left, b);
            }
        }
    }
    out
}
