#include <vector>
using namespace std;

// Count paths in topological order (Kahn): ways[v] += ways[u] for every edge u -> v, mod 1e9+7.
long long solve(int n, vector<vector<int>>& edges, int src, int dst) {
    const long long MOD = 1'000'000'007;
    vector<vector<int>> adj(n);
    vector<int> indeg(n, 0);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), ++indeg[e[1]];
    vector<long long> ways(n, 0);
    ways[src] = 1;
    vector<int> queue;
    for (int i = 0; i < n; ++i)
        if (indeg[i] == 0) queue.push_back(i);
    for (size_t h = 0; h < queue.size(); ++h) {
        int u = queue[h];
        for (int v : adj[u]) {
            ways[v] = (ways[v] + ways[u]) % MOD;
            if (--indeg[v] == 0) queue.push_back(v);
        }
    }
    return ways[dst];
}
