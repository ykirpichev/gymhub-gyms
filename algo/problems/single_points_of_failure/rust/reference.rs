pub struct Answer {
    pub bridges: Vec<(usize, usize)>,
    pub cut_vertices: Vec<usize>,
}

// Iterative DFS with low-links over edge ids (so parallel cables are not mistaken for the tree
// edge). Child u of p: low[u] > index[p] makes (p, u) a bridge; low[u] >= index[p] makes p a cut
// vertex, except the root, which is one when it has two or more DFS children.
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Answer {
    const NONE: usize = usize::MAX;
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (e, &(u, v)) in edges.iter().enumerate() {
        if u != v {
            adj[u].push((v, e));
            adj[v].push((u, e));
        }
    }
    let (mut index, mut low, mut pos) = (vec![NONE; n], vec![0usize; n], vec![0usize; n]);
    let mut cut = vec![false; n];
    let mut bridges = Vec::new();
    let mut counter = 0;
    for root in 0..n {
        if index[root] != NONE {
            continue;
        }
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        let mut root_children = 0;
        let mut frames: Vec<(usize, usize)> = vec![(root, NONE)];
        while let Some(&(u, in_edge)) = frames.last() {
            if pos[u] < adj[u].len() {
                let (v, e) = adj[u][pos[u]];
                pos[u] += 1;
                if e == in_edge {
                    continue;
                }
                if index[v] == NONE {
                    index[v] = counter;
                    low[v] = counter;
                    counter += 1;
                    frames.push((v, e));
                    if u == root {
                        root_children += 1;
                    }
                } else {
                    low[u] = low[u].min(index[v]);
                }
            } else {
                frames.pop();
                if let Some(&(p, _)) = frames.last() {
                    low[p] = low[p].min(low[u]);
                    if low[u] > index[p] {
                        bridges.push((p.min(u), p.max(u)));
                    }
                    if p != root && low[u] >= index[p] {
                        cut[p] = true;
                    }
                }
            }
        }
        if root_children >= 2 {
            cut[root] = true;
        }
    }
    bridges.sort_unstable();
    Answer { bridges, cut_vertices: (0..n).filter(|&v| cut[v]).collect() }
}
