// best[i]: best total for the first i stages. Fill left to right, then walk back to recover the stages.
pub fn solve(values: Vec<i64>) -> Vec<usize> {
    let n = values.len();
    let mut best = vec![0i64; n + 1];
    if n > 0 {
        best[1] = values[0];
    }
    for i in 2..=n {
        best[i] = best[i - 1].max(best[i - 2] + values[i - 1]);
    }
    let mut chosen = Vec::new();
    let mut i = n;
    while i >= 1 {
        if i >= 2 && best[i] == best[i - 1] {
            i -= 1;
        } else if i == 1 && best[1] == 0 {
            i -= 1;
        } else {
            chosen.push(i - 1);
            i = i.saturating_sub(2);
        }
    }
    chosen.reverse();
    chosen
}
