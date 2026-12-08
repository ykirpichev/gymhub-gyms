#include <vector>
using namespace std;

// Rerooting: one pass bottom-up gives subtree sizes and the distance sum from the root; moving the
// root from p to its child v changes every distance by +w for the n - size[v] nodes outside v's
// subtree and by -w for the size[v] inside.
vector<long long> solve(int n, vector<vector<int>>& edges) {
    vector<vector<pair<int, int>>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back({e[1], e[2]}), adj[e[1]].push_back({e[0], e[2]});
    vector<int> parent(n, -1), order{0};
    vector<long long> up_w(n, 0);
    vector<char> seen(n, 0);
    seen[0] = 1;
    for (size_t h = 0; h < order.size(); ++h)
        for (auto [v, w] : adj[order[h]])
            if (!seen[v]) seen[v] = 1, parent[v] = order[h], up_w[v] = w, order.push_back(v);
    vector<long long> size(n, 1), down(n, 0), answer(n, 0);
    for (int i = n - 1; i >= 1; --i) {
        int v = order[i], p = parent[v];
        size[p] += size[v];
        down[p] += down[v] + up_w[v] * size[v];
    }
    answer[0] = down[0];
    for (int i = 1; i < n; ++i) {
        int v = order[i];
        answer[v] = answer[parent[v]] + up_w[v] * (n - 2 * size[v]);
    }
    return answer;
}
