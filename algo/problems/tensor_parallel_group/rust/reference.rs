// For each GPU i, the widest run where it is the minimum: nearest smaller on each side with a
// monotonic stack. Candidate size = free[i] * k; ties prefer smaller k, then smaller start.
pub fn solve(free: Vec<i64>) -> (i64, usize, usize) {
    let n = free.len();
    let mut left = vec![0usize; n];
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..n {
        while stack.last().map_or(false, |&j| free[j] >= free[i]) {
            stack.pop();
        }
        left[i] = stack.last().map_or(0, |&j| j + 1);
        stack.push(i);
    }
    stack.clear();
    let mut best: Option<(i64, usize, usize)> = None; // (-size, k, start)
    for i in (0..n).rev() {
        while stack.last().map_or(false, |&j| free[j] >= free[i]) {
            stack.pop();
        }
        let right = stack.last().map_or(n - 1, |&j| j - 1);
        stack.push(i);
        let k = right - left[i] + 1;
        let cand = (-(free[i] * k as i64), k, left[i]);
        if best.map_or(true, |b| cand < b) {
            best = Some(cand);
        }
    }
    let (neg, k, start) = best.unwrap();
    if neg == 0 {
        return (0, 0, 1);
    }
    (-neg, start, k)
}
