// Aho-Corasick with a full goto table over 'a'..'z': missing transitions point where the failure
// link would lead, so the scan is one table lookup per character. Each node counts its visits;
// adding counts up the failure links (deepest first) gives every pattern's occurrences.
pub fn solve(text: String, patterns: Vec<String>) -> Vec<i64> {
    const NONE: usize = usize::MAX;
    let mut go: Vec<[usize; 26]> = vec![[NONE; 26]];
    let mut end = Vec::with_capacity(patterns.len());
    for p in &patterns {
        let mut node = 0;
        for b in p.bytes() {
            let c = (b - b'a') as usize;
            if go[node][c] == NONE {
                go[node][c] = go.len();
                go.push([NONE; 26]);
            }
            node = go[node][c];
        }
        end.push(node);
    }
    let mut fail = vec![0usize; go.len()];
    let mut order = Vec::new();
    for c in 0..26 {
        if go[0][c] == NONE {
            go[0][c] = 0;
        } else {
            order.push(go[0][c]);
        }
    }
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for c in 0..26 {
            let v = go[u][c];
            if v == NONE {
                go[u][c] = go[fail[u]][c];
            } else {
                fail[v] = go[fail[u]][c];
                order.push(v);
            }
        }
    }
    let mut hits = vec![0i64; go.len()];
    let mut node = 0;
    for b in text.bytes() {
        node = go[node][(b - b'a') as usize];
        hits[node] += 1;
    }
    for &u in order.iter().rev() {
        hits[fail[u]] += hits[u];
    }
    end.iter().map(|&e| hits[e]).collect()
}
