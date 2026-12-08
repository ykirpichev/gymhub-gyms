// prefix[i] = tokens[0] + ... + tokens[i-1]; a range sum is a difference of two prefixes.
pub fn solve(tokens: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let mut prefix = vec![0i64; tokens.len() + 1];
    for i in 0..tokens.len() {
        prefix[i + 1] = prefix[i] + tokens[i];
    }
    queries.iter().map(|&(l, r)| prefix[r + 1] - prefix[l]).collect()
}
