#include <optional>
#include <vector>
using namespace std;

// Floyd-Warshall, k outermost; stop as soon as the diagonal goes negative.
vector<vector<optional<long long>>> solve(int n, vector<vector<int>>& edges) {
    const long long INF = (long long)4e18;
    vector<vector<long long>> dist(n, vector<long long>(n, INF));
    for (int i = 0; i < n; ++i) dist[i][i] = 0;
    for (auto& e : edges) dist[e[0]][e[1]] = min(dist[e[0]][e[1]], (long long)e[2]);
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            if (dist[i][k] == INF) continue;
            for (int j = 0; j < n; ++j)
                if (dist[k][j] != INF && dist[i][k] + dist[k][j] < dist[i][j]) dist[i][j] = dist[i][k] + dist[k][j];
        }
        for (int i = 0; i < n; ++i)
            if (dist[i][i] < 0) return {};
    }
    vector<vector<optional<long long>>> out(n, vector<optional<long long>>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (dist[i][j] != INF) out[i][j] = dist[i][j];
    return out;
}
