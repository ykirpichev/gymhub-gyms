// Bottom-up merge sort that counts, for each element taken from the right half,
// how many left-half elements are still waiting (all of them are larger).
pub fn solve(nums: Vec<i64>) -> i64 {
    let n = nums.len();
    let mut a = nums;
    let mut buf = vec![0i64; n];
    let mut count = 0i64;
    let mut width = 1;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + width).min(n);
            let hi = (lo + 2 * width).min(n);
            let (mut i, mut j, mut t) = (lo, mid, lo);
            while i < mid && j < hi {
                if a[j] < a[i] {
                    buf[t] = a[j];
                    j += 1;
                    count += (mid - i) as i64;
                } else {
                    buf[t] = a[i];
                    i += 1;
                }
                t += 1;
            }
            buf[t..t + mid - i].copy_from_slice(&a[i..mid]);
            t += mid - i;
            buf[t..t + hi - j].copy_from_slice(&a[j..hi]);
            lo += 2 * width;
        }
        std::mem::swap(&mut a, &mut buf);
        width *= 2;
    }
    count
}
