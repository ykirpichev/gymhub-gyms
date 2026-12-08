// Sliding window: grow on the right; while the window reaches the target, record it and shrink.
pub fn solve(tokens: Vec<i64>, target: i64) -> usize {
    let (mut best, mut total, mut l) = (0usize, 0i64, 0usize);
    for r in 0..tokens.len() {
        total += tokens[r];
        while total >= target {
            if best == 0 || r - l + 1 < best {
                best = r - l + 1;
            }
            total -= tokens[l];
            l += 1;
        }
    }
    best
}
