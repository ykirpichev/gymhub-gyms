#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>
using namespace std;

const long long NEG = LLONG_MIN;

// Merge two (max, strictly smaller second max) pairs.
static pair<long long, long long> top2(long long a1, long long a2, long long b1, long long b2) {
    long long m1 = max(a1, b1), m2 = max(a2, b2);
    if (a1 != m1 && a1 > m2) m2 = a1;
    if (b1 != m1 && b1 > m2) m2 = b1;
    return {m1, m2};
}

// Kruskal's tree, then for every non-tree edge (u, v, w): swapping it for the heaviest tree edge on
// the u-v path that is strictly lighter than w gives the cheapest strictly worse tree through it.
// Binary lifting keeps the top two distinct weights on every 2^k jump.
long long solve(int n, vector<vector<int>>& edges) {
    int m = edges.size();
    vector<int> order(m), uf(n);
    iota(order.begin(), order.end(), 0);
    iota(uf.begin(), uf.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return edges[a][2] < edges[b][2]; });
    auto find = [&](int x) {
        while (uf[x] != x) x = uf[x] = uf[uf[x]];
        return x;
    };
    vector<char> in_tree(m, 0);
    vector<vector<pair<int, int>>> adj(n);
    long long cost = 0;
    int taken = 0;
    for (int i : order) {
        int u = edges[i][0], v = edges[i][1], ru = find(u), rv = find(v);
        if (ru == rv) continue;
        uf[ru] = rv;
        in_tree[i] = 1;
        adj[u].push_back({v, edges[i][2]});
        adj[v].push_back({u, edges[i][2]});
        cost += edges[i][2];
        ++taken;
    }
    if (taken != n - 1) return -1;
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<int> depth(n, 0), queue{0};
    vector<vector<int>> up(levels, vector<int>(n, 0));
    vector<vector<long long>> hi(levels, vector<long long>(n, NEG)), lo(levels, vector<long long>(n, NEG));
    vector<char> seen(n, 0);
    seen[0] = 1;
    for (size_t h = 0; h < queue.size(); ++h) {
        int u = queue[h];
        for (auto [v, w] : adj[u])
            if (!seen[v]) seen[v] = 1, depth[v] = depth[u] + 1, up[0][v] = u, hi[0][v] = w, queue.push_back(v);
    }
    for (int k = 1; k < levels; ++k)
        for (int v = 0; v < n; ++v) {
            int mid = up[k - 1][v];
            up[k][v] = up[k - 1][mid];
            tie(hi[k][v], lo[k][v]) = top2(hi[k - 1][v], lo[k - 1][v], hi[k - 1][mid], lo[k - 1][mid]);
        }
    auto path_top2 = [&](int a, int b) {
        long long m1 = NEG, m2 = NEG;
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) tie(m1, m2) = top2(m1, m2, hi[k][a], lo[k][a]), a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) {
                    tie(m1, m2) = top2(m1, m2, hi[k][a], lo[k][a]);
                    tie(m1, m2) = top2(m1, m2, hi[k][b], lo[k][b]);
                    a = up[k][a], b = up[k][b];
                }
            tie(m1, m2) = top2(m1, m2, hi[0][a], lo[0][a]);
            tie(m1, m2) = top2(m1, m2, hi[0][b], lo[0][b]);
        }
        return make_pair(m1, m2);
    };
    bool found = false;
    long long best = 0;
    for (int i = 0; i < m; ++i) {
        int u = edges[i][0], v = edges[i][1];
        long long w = edges[i][2];
        if (in_tree[i] || u == v) continue;
        auto [m1, m2] = path_top2(u, v);
        long long drop = m1 < w ? m1 : m2;
        if (drop != NEG && (!found || w - drop < best)) best = w - drop, found = true;
    }
    return found ? cost + best : -1;
}
