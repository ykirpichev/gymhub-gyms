// table[k][i] = max of mem[i .. i + 2^k - 1]. A query [l, r] is covered by two overlapping blocks
// of length 2^k with 2^k <= r - l + 1 < 2^(k+1): O(1) per query after O(n log n) building.
pub fn solve(mem: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let n = mem.len();
    let mut table = vec![mem];
    let mut half = 1;
    while 2 * half <= n {
        let prev = table.last().unwrap();
        let row: Vec<i64> = (0..=n - 2 * half).map(|i| prev[i].max(prev[i + half])).collect();
        table.push(row);
        half *= 2;
    }
    queries
        .iter()
        .map(|&(l, r)| {
            let k = (usize::BITS - 1 - (r - l + 1).leading_zeros()) as usize;
            table[k][l].max(table[k][r + 1 - (1 << k)])
        })
        .collect()
}
