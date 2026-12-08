// DP over subsets: fill[mask] = how full the current shard is after placing `mask`, or -1 if
// `mask` cannot be placed shard by shard. Adding item i is allowed when it fits the shard.
pub fn solve(sizes: Vec<i64>, k: i64) -> bool {
    let total: i64 = sizes.iter().sum();
    if total % k != 0 {
        return false;
    }
    let target = total / k;
    if *sizes.iter().max().unwrap() > target {
        return false;
    }
    let n = sizes.len();
    let mut fill = vec![-1i64; 1 << n];
    fill[0] = 0;
    for mask in 0..(1usize << n) {
        if fill[mask] < 0 {
            continue;
        }
        for i in 0..n {
            let next = mask | (1 << i);
            if next != mask && fill[next] < 0 && fill[mask] + sizes[i] <= target {
                fill[next] = (fill[mask] + sizes[i]) % target;
            }
        }
    }
    fill[(1 << n) - 1] == 0
}
