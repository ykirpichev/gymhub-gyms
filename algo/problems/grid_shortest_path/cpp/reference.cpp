#include <queue>
#include <string>
#include <vector>
using namespace std;

// Breadth-first search over cells numbered r * cols + c: the first time a cell is reached is
// along a shortest path.
int solve(vector<string>& grid, vector<int>& start, vector<int>& goal) {
    int rows = grid.size(), cols = grid[0].size();
    int source = start[0] * cols + start[1], target = goal[0] * cols + goal[1];
    vector<int> dist(rows * cols, -1);
    dist[source] = 0;
    queue<int> q;
    q.push(source);
    const int dr[] = {-1, 1, 0, 0}, dc[] = {0, 0, -1, 1};
    while (!q.empty()) {
        int cell = q.front();
        q.pop();
        if (cell == target) return dist[cell];
        int r = cell / cols, c = cell % cols;
        for (int d = 0; d < 4; ++d) {
            int nr = r + dr[d], nc = c + dc[d];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols || grid[nr][nc] == '#') continue;
            int next = nr * cols + nc;
            if (dist[next] == -1) {
                dist[next] = dist[cell] + 1;
                q.push(next);
            }
        }
    }
    return -1;
}
