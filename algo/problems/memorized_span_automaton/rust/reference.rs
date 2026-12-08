// A suffix automaton of doc (every substring of doc is a path from the start state), then walk
// `output` through it: on a missing transition follow suffix links, which keep the longest
// suffix of the current match that still occurs in doc.
pub fn solve(doc: String, output: String) -> String {
    const NONE: usize = usize::MAX;
    let mut next: Vec<[usize; 26]> = vec![[NONE; 26]];
    let mut link: Vec<usize> = vec![NONE];
    let mut length: Vec<usize> = vec![0];
    let mut last = 0;
    for b in doc.bytes() {
        let c = (b - b'a') as usize;
        let cur = next.len();
        next.push([NONE; 26]);
        link.push(0);
        length.push(length[last] + 1);
        let mut p = last;
        while p != NONE && next[p][c] == NONE {
            next[p][c] = cur;
            p = link[p];
        }
        if p != NONE {
            let q = next[p][c];
            if length[q] == length[p] + 1 {
                link[cur] = q;
            } else {
                let clone = next.len();
                next.push(next[q]);
                link.push(link[q]);
                length.push(length[p] + 1);
                while p != NONE && next[p][c] == q {
                    next[p][c] = clone;
                    p = link[p];
                }
                link[q] = clone;
                link[cur] = clone;
            }
        }
        last = cur;
    }
    let out = output.as_bytes();
    let (mut v, mut l, mut best, mut best_end) = (0usize, 0usize, 0usize, 0usize);
    for (i, &b) in out.iter().enumerate() {
        let c = (b - b'a') as usize;
        while v != 0 && next[v][c] == NONE {
            v = link[v];
            l = length[v];
        }
        if next[v][c] != NONE {
            v = next[v][c];
            l += 1;
        } else {
            l = 0;
        }
        if l > best {
            best = l;
            best_end = i;
        }
    }
    if best == 0 { String::new() } else { output[best_end + 1 - best..best_end + 1].to_string() }
}
