// Li Chao tree over integer x in [-10^6, 10^6], children created on demand.
const LO: i64 = -1_000_000;
const HI: i64 = 1_000_000;

fn at(f: (i64, i64), x: i64) -> i64 {
    f.0 * x + f.1
}

pub fn solve(ops: Vec<Vec<i64>>) -> Vec<i64> {
    let mut line: Vec<Option<(i64, i64)>> = vec![None];
    let mut left = vec![0usize];
    let mut right = vec![0usize];
    let mut out = Vec::new();
    for op in &ops {
        if op[0] == 0 {
            let mut f = (op[1], op[2]);
            let (mut node, mut lo, mut hi) = (0usize, LO, HI);
            loop {
                let mut g = match line[node] {
                    None => {
                        line[node] = Some(f);
                        break;
                    }
                    Some(g) => g,
                };
                let mid = lo + (hi - lo) / 2;
                if at(f, mid) < at(g, mid) {
                    line[node] = Some(f);
                    std::mem::swap(&mut f, &mut g);
                }
                if lo == hi {
                    break;
                }
                let go_left = at(f, lo) < at(g, lo);
                let go_right = !go_left && at(f, hi) < at(g, hi);
                if !go_left && !go_right {
                    break;
                }
                let existing = if go_left { left[node] } else { right[node] };
                let next = if existing != 0 {
                    existing
                } else {
                    line.push(None);
                    left.push(0);
                    right.push(0);
                    let id = line.len() - 1;
                    if go_left {
                        left[node] = id;
                    } else {
                        right[node] = id;
                    }
                    id
                };
                if go_left {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
                node = next;
            }
        } else {
            let x = op[1];
            let (mut node, mut lo, mut hi) = (0usize, LO, HI);
            let mut best = i64::MAX;
            loop {
                if let Some(g) = line[node] {
                    best = best.min(at(g, x));
                }
                let mid = lo + (hi - lo) / 2;
                let next = if x <= mid {
                    hi = mid;
                    left[node]
                } else {
                    lo = mid + 1;
                    right[node]
                };
                if next == 0 {
                    break;
                }
                node = next;
            }
            out.push(best);
        }
    }
    out
}
