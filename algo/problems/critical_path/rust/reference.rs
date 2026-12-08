use std::collections::{HashMap, VecDeque};

// Topological order (Kahn) over op indices; each op starts when its latest dependency finishes.
// `via` remembers which dependency set the start (the smallest name on ties), to walk the path back.
pub fn solve(ops: Vec<(String, i64, Vec<String>)>) -> (i64, Vec<String>) {
    let n = ops.len();
    let id: HashMap<&str, usize> = ops.iter().enumerate().map(|(i, op)| (op.0.as_str(), i)).collect();
    let mut deps = vec![Vec::new(); n];
    let mut users = vec![Vec::new(); n];
    for (i, op) in ops.iter().enumerate() {
        for d in &op.2 {
            match id.get(d.as_str()) {
                Some(&j) => {
                    deps[i].push(j);
                    users[j].push(i);
                }
                None => return (-1, vec![]),
            }
        }
    }
    let mut waiting: Vec<usize> = deps.iter().map(|d| d.len()).collect();
    let mut ready: VecDeque<usize> = (0..n).filter(|&i| waiting[i] == 0).collect();
    let mut finish = vec![0i64; n];
    let mut via: Vec<Option<usize>> = vec![None; n];
    let mut done = 0;
    while let Some(op) = ready.pop_front() {
        done += 1;
        let start = deps[op].iter().map(|&d| finish[d]).max().unwrap_or(0);
        via[op] = deps[op].iter().copied().filter(|&d| finish[d] == start).min_by(|&a, &b| ops[a].0.cmp(&ops[b].0));
        finish[op] = start + ops[op].1;
        for &u in &users[op] {
            waiting[u] -= 1;
            if waiting[u] == 0 {
                ready.push_back(u);
            }
        }
    }
    if done < n {
        return (-1, vec![]);
    }
    if n == 0 {
        return (0, vec![]);
    }
    let makespan = *finish.iter().max().unwrap();
    let mut node = (0..n).filter(|&i| finish[i] == makespan).min_by(|&a, &b| ops[a].0.cmp(&ops[b].0));
    let mut path = Vec::new();
    while let Some(i) = node {
        path.push(ops[i].0.clone());
        node = via[i];
    }
    path.reverse();
    (makespan, path)
}
