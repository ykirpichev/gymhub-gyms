use std::collections::VecDeque;

// Breadth-first search over cells numbered r * cols + c: the first time a cell is reached is
// along a shortest path.
pub fn solve(grid: Vec<String>, start: (usize, usize), goal: (usize, usize)) -> i64 {
    let rows = grid.len();
    let cols = grid[0].len();
    let open: Vec<bool> = grid.iter().flat_map(|line| line.bytes().map(|b| b != b'#')).collect();
    let (source, target) = (start.0 * cols + start.1, goal.0 * cols + goal.1);
    let mut dist = vec![-1i64; rows * cols];
    dist[source] = 0;
    let mut queue = VecDeque::from(vec![source]);
    while let Some(cell) = queue.pop_front() {
        if cell == target {
            return dist[cell];
        }
        let (r, c) = (cell / cols, cell % cols);
        let mut neighbors = Vec::with_capacity(4);
        if r > 0 { neighbors.push(cell - cols); }
        if r + 1 < rows { neighbors.push(cell + cols); }
        if c > 0 { neighbors.push(cell - 1); }
        if c + 1 < cols { neighbors.push(cell + 1); }
        for next in neighbors {
            if open[next] && dist[next] == -1 {
                dist[next] = dist[cell] + 1;
                queue.push_back(next);
            }
        }
    }
    -1
}
