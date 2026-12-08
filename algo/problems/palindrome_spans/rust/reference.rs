// Manacher: d1 (odd centres) and d2 (even centres) from mirrored radii inside the right-most palindrome.
pub fn solve(s: String) -> Vec<i64> {
    let s = s.as_bytes();
    let n = s.len() as i64;
    let at = |i: i64| s[i as usize];
    let mut d1 = vec![0i64; n as usize];
    let (mut l, mut r) = (0i64, -1i64);
    for i in 0..n {
        let mut k = if i > r { 1 } else { d1[(l + r - i) as usize].min(r - i + 1) };
        while i - k >= 0 && i + k < n && at(i - k) == at(i + k) {
            k += 1;
        }
        d1[i as usize] = k;
        if i + k - 1 > r {
            l = i - k + 1;
            r = i + k - 1;
        }
    }
    let mut d2 = vec![0i64; n as usize];
    l = 0;
    r = -1;
    for i in 0..n {
        let mut k = if i > r { 0 } else { d2[(l + r - i + 1) as usize].min(r - i + 1) };
        while i - k - 1 >= 0 && i + k < n && at(i - k - 1) == at(i + k) {
            k += 1;
        }
        d2[i as usize] = k;
        if i + k - 1 > r {
            l = i - k;
            r = i + k - 1;
        }
    }
    let (mut count, mut best_len, mut best_start) = (0i64, 0i64, 0i64);
    for i in 0..n {
        let (a, b) = (d1[i as usize], d2[i as usize]);
        count += a + b;
        for &(len, start) in &[(2 * a - 1, i - a + 1), (2 * b, i - b)] {
            if len > best_len || (len == best_len && start < best_start) {
                best_len = len;
                best_start = start;
            }
        }
    }
    vec![count, best_start, best_len]
}
