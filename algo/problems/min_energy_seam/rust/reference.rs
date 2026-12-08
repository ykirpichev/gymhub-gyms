// Shortest path in a DAG whose order is the rows: dist per column, parent column per pixel, then walk back.
pub fn solve(energy: Vec<Vec<i64>>) -> Vec<usize> {
    let rows = energy.len();
    let cols = energy[0].len();
    let mut dist = energy[0].clone();
    let mut next = vec![0i64; cols];
    let mut parent = vec![vec![0usize; cols]; rows];
    for r in 1..rows {
        for c in 0..cols {
            let mut p = c;
            if c > 0 && dist[c - 1] < dist[p] {
                p = c - 1;
            }
            if c + 1 < cols && dist[c + 1] < dist[p] {
                p = c + 1;
            }
            next[c] = energy[r][c] + dist[p];
            parent[r][c] = p;
        }
        std::mem::swap(&mut dist, &mut next);
    }
    let mut c = (0..cols).min_by_key(|&c| dist[c]).unwrap();
    let mut seam = vec![0usize; rows];
    for r in (0..rows).rev() {
        seam[r] = c;
        c = parent[r][c];
    }
    seam
}
