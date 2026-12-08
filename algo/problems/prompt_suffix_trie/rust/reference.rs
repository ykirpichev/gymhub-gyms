pub struct Answer {
    pub distinct: i64,
    pub counts: Vec<i64>,
}

// Insert every suffix into a trie: each node is one distinct substring, and the number of
// suffixes passing through it is how often that substring occurs.
pub fn solve(text: String, queries: Vec<String>) -> Answer {
    let bytes = text.as_bytes();
    let mut child: Vec<[usize; 26]> = vec![[0; 26]];
    let mut count = vec![0i64];
    for i in 0..bytes.len() {
        let mut node = 0;
        for &b in &bytes[i..] {
            let c = (b - b'a') as usize;
            if child[node][c] == 0 {
                child[node][c] = child.len();
                child.push([0; 26]);
                count.push(0);
            }
            node = child[node][c];
            count[node] += 1;
        }
    }
    let counts = queries
        .iter()
        .map(|q| {
            let mut node = 0;
            for b in q.bytes() {
                node = child[node][(b - b'a') as usize];
                if node == 0 {
                    return 0;
                }
            }
            count[node]
        })
        .collect();
    Answer { distinct: child.len() as i64 - 1, counts }
}
