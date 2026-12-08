// LF mapping: row -> first[c] + (number of c above row in the last column). Walk from row 0, then reverse.
pub fn solve(last: String) -> String {
    let bytes = last.as_bytes();
    let n = bytes.len();
    let mut count = [0usize; 256];
    let mut rank = vec![0usize; n];
    for (i, &c) in bytes.iter().enumerate() {
        rank[i] = count[c as usize];
        count[c as usize] += 1;
    }
    let mut first = [0usize; 256];
    let mut total = 0;
    for c in 0..256 {
        first[c] = total;
        total += count[c];
    }
    let mut out = vec![0u8; n - 1];
    let mut row = 0;
    for k in (0..n - 1).rev() {
        let c = bytes[row];
        out[k] = c;
        row = first[c as usize] + rank[row];
    }
    String::from_utf8(out).unwrap()
}
