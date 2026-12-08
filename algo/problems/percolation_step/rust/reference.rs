fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn unite(parent: &mut Vec<usize>, size: &mut Vec<usize>, a: usize, b: usize) {
    let (mut a, mut b) = (find(parent, a), find(parent, b));
    if a == b {
        return;
    }
    if size[a] < size[b] {
        std::mem::swap(&mut a, &mut b);
    }
    parent[b] = a;
    size[a] += size[b];
}

// Union-find over the cells plus two virtual sites, TOP (n*n) and BOTTOM (n*n + 1).
pub fn solve(n: usize, opens: Vec<(usize, usize)>) -> i64 {
    let (top, bottom) = (n * n, n * n + 1);
    let mut parent: Vec<usize> = (0..n * n + 2).collect();
    let mut size = vec![1usize; n * n + 2];
    let mut is_open = vec![false; n * n];
    for (step, &(r, c)) in opens.iter().enumerate() {
        let cell = r * n + c;
        is_open[cell] = true;
        if r == 0 {
            unite(&mut parent, &mut size, cell, top);
        }
        if r == n - 1 {
            unite(&mut parent, &mut size, cell, bottom);
        }
        if r > 0 && is_open[cell - n] {
            unite(&mut parent, &mut size, cell, cell - n);
        }
        if r + 1 < n && is_open[cell + n] {
            unite(&mut parent, &mut size, cell, cell + n);
        }
        if c > 0 && is_open[cell - 1] {
            unite(&mut parent, &mut size, cell, cell - 1);
        }
        if c + 1 < n && is_open[cell + 1] {
            unite(&mut parent, &mut size, cell, cell + 1);
        }
        if find(&mut parent, top) == find(&mut parent, bottom) {
            return step as i64 + 1;
        }
    }
    -1
}
