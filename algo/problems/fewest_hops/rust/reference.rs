// BFS by levels without a queue: [.., end] is reachable in `hops` hops; far is the next level's end.
pub fn solve(reach: Vec<i64>) -> i64 {
    let n = reach.len() as i64;
    let (mut hops, mut end, mut far) = (0i64, 0i64, 0i64);
    for i in 0..n - 1 {
        far = far.max(i + reach[i as usize]);
        if i == end {
            if far <= i {
                return -1;
            }
            hops += 1;
            end = far;
            if end >= n - 1 {
                return hops;
            }
        }
    }
    hops
}
