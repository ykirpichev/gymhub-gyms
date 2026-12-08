// Prefix function; the shortest period of s[..i+1] is i + 1 - pi[i].
pub fn solve(s: String) -> Vec<usize> {
    let s = s.as_bytes();
    let n = s.len();
    let mut pi = vec![0usize; n];
    let mut k = 0;
    for i in 1..n {
        while k > 0 && s[i] != s[k] {
            k = pi[k - 1];
        }
        if s[i] == s[k] {
            k += 1;
        }
        pi[i] = k;
    }
    (0..n).map(|i| i + 1 - pi[i]).collect()
}
