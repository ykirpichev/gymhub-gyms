// S[i][j] = sum of grid[0..i-1][0..j-1]; a rectangle is four corners of S (inclusion-exclusion).
pub fn solve(grid: Vec<Vec<i64>>, queries: Vec<(usize, usize, usize, usize)>) -> Vec<i64> {
    let (rows, cols) = (grid.len(), grid[0].len());
    let mut s = vec![vec![0i64; cols + 1]; rows + 1];
    for i in 0..rows {
        let mut running = 0i64;
        for j in 0..cols {
            running += grid[i][j];
            s[i + 1][j + 1] = s[i][j + 1] + running;
        }
    }
    queries
        .iter()
        .map(|&(r1, c1, r2, c2)| s[r2 + 1][c2 + 1] - s[r1][c2 + 1] - s[r2 + 1][c1] + s[r1][c1])
        .collect()
}
