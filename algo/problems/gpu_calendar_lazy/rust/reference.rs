pub enum Op {
    Add(usize, usize, i64),
    Max(usize, usize),
    Sum(usize, usize),
}

// A segment tree that keeps max and sum per node, with a lazy "add x to the whole range" tag that
// is pushed to the children only when a query or update goes below the node.
struct Tree {
    mx: Vec<i64>,
    sm: Vec<i64>,
    lz: Vec<i64>,
}

impl Tree {
    fn apply(&mut self, i: usize, lo: usize, hi: usize, x: i64) {
        self.mx[i] += x;
        self.sm[i] += x * (hi - lo + 1) as i64;
        self.lz[i] += x;
    }

    fn push(&mut self, i: usize, lo: usize, mid: usize, hi: usize) {
        let x = self.lz[i];
        if x != 0 {
            self.apply(2 * i, lo, mid, x);
            self.apply(2 * i + 1, mid + 1, hi, x);
            self.lz[i] = 0;
        }
    }

    fn update(&mut self, i: usize, lo: usize, hi: usize, l: usize, r: usize, x: i64) {
        if l <= lo && hi <= r {
            return self.apply(i, lo, hi, x);
        }
        let mid = (lo + hi) / 2;
        self.push(i, lo, mid, hi);
        if l <= mid {
            self.update(2 * i, lo, mid, l, r, x);
        }
        if r > mid {
            self.update(2 * i + 1, mid + 1, hi, l, r, x);
        }
        self.mx[i] = self.mx[2 * i].max(self.mx[2 * i + 1]);
        self.sm[i] = self.sm[2 * i] + self.sm[2 * i + 1];
    }

    fn query(&mut self, i: usize, lo: usize, hi: usize, l: usize, r: usize) -> (i64, i64) {
        if l <= lo && hi <= r {
            return (self.mx[i], self.sm[i]);
        }
        let mid = (lo + hi) / 2;
        self.push(i, lo, mid, hi);
        if r <= mid {
            return self.query(2 * i, lo, mid, l, r);
        }
        if l > mid {
            return self.query(2 * i + 1, mid + 1, hi, l, r);
        }
        let (m1, s1) = self.query(2 * i, lo, mid, l, r);
        let (m2, s2) = self.query(2 * i + 1, mid + 1, hi, l, r);
        (m1.max(m2), s1 + s2)
    }
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64> {
    let mut tree = Tree { mx: vec![0; 4 * n], sm: vec![0; 4 * n], lz: vec![0; 4 * n] };
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Add(l, r, x) => tree.update(1, 0, n - 1, l, r, x),
            Op::Max(l, r) => out.push(tree.query(1, 0, n - 1, l, r).0),
            Op::Sum(l, r) => out.push(tree.query(1, 0, n - 1, l, r).1),
        }
    }
    out
}
