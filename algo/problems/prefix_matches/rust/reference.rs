// Z-function of prompt + '#' + log; the entries after the separator are the answers.
pub fn solve(prompt: String, log: String) -> Vec<usize> {
    let mut w = prompt.clone().into_bytes();
    w.push(b'#');
    w.extend_from_slice(log.as_bytes());
    let n = w.len();
    let mut z = vec![0usize; n];
    let (mut l, mut r) = (0, 0);
    for i in 1..n {
        if i < r {
            z[i] = (r - i).min(z[i - l]);
        }
        while i + z[i] < n && w[z[i]] == w[i + z[i]] {
            z[i] += 1;
        }
        if i + z[i] > r {
            l = i;
            r = i + z[i];
        }
    }
    z[prompt.len() + 1..].to_vec()
}
