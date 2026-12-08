fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

// Kruskal: edges by weight, union-find to skip edges inside a component.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> i64 {
    let mut sorted = edges;
    sorted.sort_unstable_by_key(|e| e.2);
    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let (mut total, mut taken) = (0i64, 0usize);
    for (u, v, w) in sorted {
        if taken == n - 1 {
            break;
        }
        let (mut ru, mut rv) = (find(&mut parent, u), find(&mut parent, v));
        if ru == rv {
            continue;
        }
        if size[ru] < size[rv] {
            std::mem::swap(&mut ru, &mut rv);
        }
        parent[rv] = ru;
        size[ru] += size[rv];
        total += w;
        taken += 1;
    }
    if taken == n - 1 { total } else { -1 }
}
