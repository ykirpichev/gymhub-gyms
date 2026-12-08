#include <algorithm>
#include <utility>
#include <vector>
using namespace std;

struct Result {
    vector<pair<int, int>> bridges;
    vector<int> cut_vertices;
};

// Iterative DFS with low-links over edge ids (so parallel cables are not mistaken for the tree
// edge). Child u of p: low[u] > index[p] makes (p, u) a bridge; low[u] >= index[p] makes p a cut
// vertex, except the root, which is one when it has two or more DFS children.
Result solve(int n, vector<vector<int>>& edges) {
    vector<vector<pair<int, int>>> adj(n);
    for (int e = 0; e < (int)edges.size(); ++e) {
        int u = edges[e][0], v = edges[e][1];
        if (u != v) adj[u].push_back({v, e}), adj[v].push_back({u, e});
    }
    vector<int> index(n, -1), low(n), pos(n, 0);
    vector<char> cut(n, 0);
    Result result;
    int counter = 0;
    for (int root = 0; root < n; ++root) {
        if (index[root] != -1) continue;
        index[root] = low[root] = counter++;
        int root_children = 0;
        vector<pair<int, int>> frames{{root, -1}};
        while (!frames.empty()) {
            auto [u, in_edge] = frames.back();
            if (pos[u] < (int)adj[u].size()) {
                auto [v, e] = adj[u][pos[u]++];
                if (e == in_edge) continue;
                if (index[v] == -1) {
                    index[v] = low[v] = counter++;
                    frames.push_back({v, e});
                    if (u == root) ++root_children;
                } else {
                    low[u] = min(low[u], index[v]);
                }
            } else {
                frames.pop_back();
                if (frames.empty()) continue;
                int p = frames.back().first;
                low[p] = min(low[p], low[u]);
                if (low[u] > index[p]) result.bridges.push_back({min(p, u), max(p, u)});
                if (p != root && low[u] >= index[p]) cut[p] = 1;
            }
        }
        if (root_children >= 2) cut[root] = 1;
    }
    sort(result.bridges.begin(), result.bridges.end());
    for (int v = 0; v < n; ++v)
        if (cut[v]) result.cut_vertices.push_back(v);
    return result;
}
