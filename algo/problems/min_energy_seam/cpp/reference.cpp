#include <algorithm>
#include <vector>
using namespace std;

// Shortest path in a DAG whose order is the rows: dist per column, parent column per pixel, then walk back.
vector<int> solve(vector<vector<int>>& energy) {
    int rows = energy.size(), cols = energy[0].size();
    vector<long long> dist(energy[0].begin(), energy[0].end()), next(cols);
    vector<vector<int>> parent(rows, vector<int>(cols, 0));
    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int p = c;
            if (c > 0 && dist[c - 1] < dist[p]) p = c - 1;
            if (c + 1 < cols && dist[c + 1] < dist[p]) p = c + 1;
            next[c] = energy[r][c] + dist[p];
            parent[r][c] = p;
        }
        swap(dist, next);
    }
    int c = min_element(dist.begin(), dist.end()) - dist.begin();
    vector<int> seam(rows);
    for (int r = rows - 1; r >= 0; --r) {
        seam[r] = c;
        c = parent[r][c];
    }
    return seam;
}
