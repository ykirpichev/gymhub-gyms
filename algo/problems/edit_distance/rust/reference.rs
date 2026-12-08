// Two rolling rows of the DP table: prev is row i-1, cur is row i.
pub fn solve(a: String, b: String) -> i64 {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut prev: Vec<i64> = (0..=b.len() as i64).collect();
    let mut cur = vec![0i64; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i as i64;
        for j in 1..=b.len() {
            let replace = prev[j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = replace.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
