pub enum Op {
    Add(usize, i64),
    Sum(usize, usize),
    Find(i64),
}

// A Fenwick tree over shard counts. find(k) walks down from the highest power of two, skipping
// every block whose total is still below k.
pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64> {
    let mut tree = vec![0i64; n + 1];
    let mut total = 0i64;
    let mut top = 1usize;
    while top * 2 <= n {
        top *= 2;
    }
    let prefix = |tree: &Vec<i64>, mut i: usize| {
        let mut s = 0;
        while i > 0 {
            s += tree[i];
            i &= i - 1;
        }
        s
    };
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Add(i, d) => {
                total += d;
                let mut i = i + 1;
                while i <= n {
                    tree[i] += d;
                    i += i & i.wrapping_neg();
                }
            }
            Op::Sum(l, r) => out.push(prefix(&tree, r + 1) - prefix(&tree, l)),
            Op::Find(mut k) => {
                if k > total {
                    out.push(-1);
                    continue;
                }
                let (mut pos, mut step) = (0usize, top);
                while step > 0 {
                    if pos + step <= n && tree[pos + step] < k {
                        pos += step;
                        k -= tree[pos];
                    }
                    step >>= 1;
                }
                out.push(pos as i64);
            }
        }
    }
    out
}
