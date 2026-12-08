#include <vector>
using namespace std;

// S[i][j] = sum of grid[0..i-1][0..j-1]; a rectangle is four corners of S (inclusion-exclusion).
vector<long long> solve(vector<vector<int>>& grid, vector<vector<int>>& queries) {
    size_t rows = grid.size(), cols = grid[0].size();
    vector<vector<long long>> S(rows + 1, vector<long long>(cols + 1, 0));
    for (size_t i = 0; i < rows; ++i) {
        long long running = 0;
        for (size_t j = 0; j < cols; ++j) {
            running += grid[i][j];
            S[i + 1][j + 1] = S[i][j + 1] + running;
        }
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int r1 = q[0], c1 = q[1], r2 = q[2], c2 = q[3];
        out.push_back(S[r2 + 1][c2 + 1] - S[r1][c2 + 1] - S[r2 + 1][c1] + S[r1][c1]);
    }
    return out;
}
