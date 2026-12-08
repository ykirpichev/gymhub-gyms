// Memoized backtracking: splits[i] = every segmentation of text[i..], built once per position.
pub fn solve(text: String, vocab: Vec<String>) -> Vec<String> {
    let mut pieces = vocab;
    pieces.sort_unstable();
    pieces.dedup();
    let n = text.len();
    let mut splits: Vec<Vec<String>> = vec![Vec::new(); n + 1];
    splits[n].push(String::new());
    for i in (0..n).rev() {
        let mut here = Vec::new();
        for p in &pieces {
            if text[i..].starts_with(p.as_str()) {
                for rest in &splits[i + p.len()] {
                    here.push(if rest.is_empty() { p.clone() } else { format!("{} {}", p, rest) });
                }
            }
        }
        splits[i] = here;
    }
    let mut out = std::mem::take(&mut splits[0]);
    out.sort_unstable();
    out
}
