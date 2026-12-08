// Iterative Tarjan: index = discovery order, low = smallest index reachable through the DFS
// subtree plus one back edge to a node still on the stack. A node with low == index roots a
// component: pop the stack down to it. Components come out in reverse topological order.
fn tarjan(adj: &[Vec<usize>]) -> (Vec<usize>, usize) {
    let n = adj.len();
    const NONE: usize = usize::MAX;
    let (mut index, mut low, mut comp, mut pos) = (vec![NONE; n], vec![0; n], vec![NONE; n], vec![0; n]);
    let mut on_stack = vec![false; n];
    let (mut stack, mut frames): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    let (mut counter, mut count) = (0, 0);
    for start in 0..n {
        if index[start] != NONE {
            continue;
        }
        index[start] = counter;
        low[start] = counter;
        counter += 1;
        stack.push(start);
        on_stack[start] = true;
        frames.push(start);
        while let Some(&u) = frames.last() {
            if pos[u] < adj[u].len() {
                let v = adj[u][pos[u]];
                pos[u] += 1;
                if index[v] == NONE {
                    index[v] = counter;
                    low[v] = counter;
                    counter += 1;
                    stack.push(v);
                    on_stack[v] = true;
                    frames.push(v);
                } else if on_stack[v] && index[v] < low[u] {
                    low[u] = index[v];
                }
            } else {
                frames.pop();
                if let Some(&p) = frames.last() {
                    low[p] = low[p].min(low[u]);
                }
                if low[u] == index[u] {
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        comp[w] = count;
                        if w == u {
                            break;
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    (comp, count)
}

pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
    }
    let (comp, count) = tarjan(&adj);
    let mut comps = vec![Vec::new(); count];
    for v in 0..n {
        comps[comp[v]].push(v); // each comes out sorted
    }
    comps.sort_unstable();
    comps
}
