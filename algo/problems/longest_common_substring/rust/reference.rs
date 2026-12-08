// Ukkonen's online suffix tree of a + '#' + b + '$', then the deepest node with leaves from both strings.
const NONE: usize = usize::MAX;

fn code(c: u8) -> usize {
    match c {
        b'#' => 26,
        b'$' => 27,
        _ => (c - b'a') as usize,
    }
}

pub fn solve(a: String, b: String) -> usize {
    let mut text = a.clone().into_bytes();
    text.push(b'#');
    text.extend_from_slice(b.as_bytes());
    text.push(b'$');
    let s = text;
    let n = s.len();
    let mut start = vec![0usize];
    let mut end = vec![0usize];
    let mut link = vec![0usize];
    let mut kids: Vec<[usize; 28]> = vec![[NONE; 28]];
    let (mut active, mut edge, mut length, mut remainder) = (0usize, 0usize, 0usize, 0usize);
    for pos in 0..n {
        let c = code(s[pos]);
        remainder += 1;
        let mut last = 0usize;
        while remainder > 0 {
            if length == 0 {
                edge = pos;
            }
            let e = code(s[edge]);
            let nxt = kids[active][e];
            if nxt == NONE {
                start.push(pos);
                end.push(n);
                link.push(0);
                kids.push([NONE; 28]);
                kids[active][e] = start.len() - 1;
                if last != 0 {
                    link[last] = active;
                    last = 0;
                }
            } else {
                let span = end[nxt].min(pos + 1) - start[nxt];
                if length >= span {
                    edge += span;
                    length -= span;
                    active = nxt;
                    continue;
                }
                if code(s[start[nxt] + length]) == c {
                    if last != 0 {
                        link[last] = active;
                    }
                    length += 1;
                    break;
                }
                start.push(start[nxt]);
                end.push(start[nxt] + length);
                link.push(0);
                kids.push([NONE; 28]);
                let split = start.len() - 1;
                kids[active][e] = split;
                start.push(pos);
                end.push(n);
                link.push(0);
                kids.push([NONE; 28]);
                let leaf = start.len() - 1;
                kids[split][c] = leaf;
                start[nxt] += length;
                let first = code(s[start[nxt]]);
                kids[split][first] = nxt;
                if last != 0 {
                    link[last] = split;
                }
                last = split;
            }
            remainder -= 1;
            if active == 0 && length > 0 {
                length -= 1;
                edge = pos + 1 - remainder;
            } else if active != 0 {
                active = link[active];
            }
        }
    }
    let m = start.len();
    let sep = a.len();
    let mut depth = vec![0usize; m];
    let mut order = Vec::with_capacity(m);
    let mut stack = vec![0usize];
    while let Some(v) = stack.pop() {
        order.push(v);
        for &u in kids[v].iter() {
            if u != NONE {
                depth[u] = depth[v] + end[u].min(n) - start[u];
                stack.push(u);
            }
        }
    }
    let mut side = vec![0u8; m];
    let mut best = 0;
    for &v in order.iter().rev() {
        let mut leaf = true;
        for &u in kids[v].iter() {
            if u != NONE {
                leaf = false;
                side[v] |= side[u];
            }
        }
        if leaf {
            side[v] = if n - depth[v] <= sep { 1 } else { 2 };
        } else if side[v] == 3 && depth[v] > best {
            best = depth[v];
        }
    }
    best
}
