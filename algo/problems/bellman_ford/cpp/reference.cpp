#include <climits>
#include <optional>
#include <vector>
using namespace std;

// Bellman-Ford with an early stop; a change in round n means a negative cycle is reachable.
vector<optional<long long>> solve(int n, vector<vector<int>>& edges, int source) {
    const long long INF = LLONG_MAX;
    vector<long long> dist(n, INF);
    dist[source] = 0;
    for (int round = 0; round < n; ++round) {
        bool changed = false;
        for (auto& e : edges) {
            if (dist[e[0]] != INF && dist[e[0]] + e[2] < dist[e[1]]) {
                dist[e[1]] = dist[e[0]] + e[2];
                changed = true;
            }
        }
        if (!changed) {
            vector<optional<long long>> out(n);
            for (int v = 0; v < n; ++v)
                if (dist[v] != INF) out[v] = dist[v];
            return out;
        }
    }
    return {};
}
