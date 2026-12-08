// Patience sorting: tails[i] is the smallest tail of an increasing subsequence of length i + 1.
pub fn solve(nums: Vec<i64>) -> usize {
    let mut tails: Vec<i64> = Vec::new();
    for x in nums {
        let i = tails.partition_point(|&t| t < x);
        if i == tails.len() {
            tails.push(x);
        } else {
            tails[i] = x;
        }
    }
    tails.len()
}
