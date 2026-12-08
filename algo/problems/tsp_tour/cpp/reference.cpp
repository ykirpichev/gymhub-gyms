#include <climits>
#include <vector>
using namespace std;

// Held-Karp: best[mask][j] = shortest path from 0 through exactly the centres in mask, ending at j.
long long solve(vector<vector<int>>& dist) {
    int n = dist.size();
    if (n == 1) return 0;
    int m = n - 1;
    const long long INF = LLONG_MAX / 4;
    vector<vector<long long>> best(1 << m, vector<long long>(m, INF));
    for (int j = 0; j < m; ++j) best[1 << j][j] = dist[0][j + 1];
    for (int mask = 1; mask < (1 << m); ++mask)
        for (int j = 0; j < m; ++j) {
            long long here = best[mask][j];
            if (here >= INF) continue;
            for (int k = 0; k < m; ++k)
                if (!(mask >> k & 1)) {
                    long long cost = here + dist[j + 1][k + 1];
                    if (cost < best[mask | 1 << k][k]) best[mask | 1 << k][k] = cost;
                }
        }
    long long answer = INF;
    for (int j = 0; j < m; ++j) answer = min(answer, best[(1 << m) - 1][j] + dist[j + 1][0]);
    return answer;
}
