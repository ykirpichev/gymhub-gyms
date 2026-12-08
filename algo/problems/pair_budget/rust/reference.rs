// Sort, then two pointers: if the smallest and largest fit, every model between them fits
// with the smallest too.
pub fn solve(sizes: Vec<i64>, budget: i64) -> i64 {
    let mut a = sizes;
    a.sort_unstable();
    let mut pairs = 0i64;
    if a.len() < 2 {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, a.len() - 1);
    while lo < hi {
        if a[lo] + a[hi] <= budget {
            pairs += (hi - lo) as i64;
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    pairs
}
