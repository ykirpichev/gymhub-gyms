// Mo's algorithm: sort queries by (block of l, r alternating), slide the window, O(1) per step.
pub fn solve(tokens: Vec<usize>, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let n = tokens.len();
    let q = queries.len();
    let block = ((n as f64 / (q.max(1) as f64).sqrt()) as usize).max(1);
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| {
        let (ba, bb) = (queries[a].0 / block, queries[b].0 / block);
        if ba != bb {
            ba.cmp(&bb)
        } else if ba % 2 == 0 {
            queries[a].1.cmp(&queries[b].1)
        } else {
            queries[b].1.cmp(&queries[a].1)
        }
    });
    let mut count = vec![0usize; tokens.iter().cloned().max().unwrap_or(0) + 1];
    let mut out = vec![0usize; q];
    let (mut lo, mut hi) = (0usize, 0usize); // window tokens[lo..hi), half-open
    let mut repeated = 0usize;
    for &i in &order {
        let (l, r) = (queries[i].0, queries[i].1 + 1);
        while hi < r {
            count[tokens[hi]] += 1;
            if count[tokens[hi]] == 2 {
                repeated += 1;
            }
            hi += 1;
        }
        while lo > l {
            lo -= 1;
            count[tokens[lo]] += 1;
            if count[tokens[lo]] == 2 {
                repeated += 1;
            }
        }
        while hi > r {
            hi -= 1;
            if count[tokens[hi]] == 2 {
                repeated -= 1;
            }
            count[tokens[hi]] -= 1;
        }
        while lo < l {
            if count[tokens[lo]] == 2 {
                repeated -= 1;
            }
            count[tokens[lo]] -= 1;
            lo += 1;
        }
        out[i] = repeated;
    }
    out
}
