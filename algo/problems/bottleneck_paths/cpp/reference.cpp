#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>
using namespace std;

// The widest route between two hosts runs along the maximum spanning forest (cycle property).
// Build it with Kruskal from the widest link down, then answer each query with binary lifting
// that carries the narrowest link on every 2^k jump.
vector<long long> solve(int n, vector<vector<int>>& links, vector<vector<int>>& queries) {
    vector<int> order(links.size()), uf(n);
    iota(order.begin(), order.end(), 0);
    iota(uf.begin(), uf.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return links[a][2] > links[b][2]; });
    auto find = [&](int x) {
        while (uf[x] != x) x = uf[x] = uf[uf[x]];
        return x;
    };
    vector<vector<pair<int, int>>> adj(n);
    for (int e : order) {
        int u = links[e][0], v = links[e][1], ru = find(u), rv = find(v);
        if (ru != rv) uf[ru] = rv, adj[u].push_back({v, links[e][2]}), adj[v].push_back({u, links[e][2]});
    }
    vector<int> comp(n, -1), depth(n, 0), up0(n);
    vector<long long> low0(n, LLONG_MAX);
    iota(up0.begin(), up0.end(), 0);
    for (int root = 0; root < n; ++root) {
        if (comp[root] != -1) continue;
        comp[root] = root;
        vector<int> queue{root};
        for (size_t h = 0; h < queue.size(); ++h) {
            int u = queue[h];
            for (auto [v, b] : adj[u])
                if (comp[v] == -1) comp[v] = root, depth[v] = depth[u] + 1, up0[v] = u, low0[v] = b, queue.push_back(v);
        }
    }
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<vector<int>> up{up0};
    vector<vector<long long>> low{low0};
    for (int k = 1; k < levels; ++k) {
        vector<int> nu(n);
        vector<long long> nl(n);
        for (int v = 0; v < n; ++v) nu[v] = up[k - 1][up[k - 1][v]], nl[v] = min(low[k - 1][v], low[k - 1][up[k - 1][v]]);
        up.push_back(nu);
        low.push_back(nl);
    }
    vector<long long> answers;
    for (auto& q : queries) {
        int a = q[0], b = q[1];
        if (comp[a] != comp[b]) {
            answers.push_back(-1);
            continue;
        }
        long long best = LLONG_MAX;
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) best = min(best, low[k][a]), a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) best = min({best, low[k][a], low[k][b]}), a = up[k][a], b = up[k][b];
            best = min({best, low0[a], low0[b]});
        }
        answers.push_back(best);
    }
    return answers;
}
