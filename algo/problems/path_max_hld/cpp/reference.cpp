#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Heavy-light decomposition with an iterative max segment tree over chain positions.
vector<long long> solve(int n, vector<vector<int>>& edges, vector<long long>& values, vector<vector<long long>>& queries) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), adj[e[1]].push_back(e[0]);
    vector<int> parent(n, -1), depth(n, 0), order = {0}, size(n, 1), heavy(n, -1), head(n), pos(n);
    for (size_t i = 0; i < order.size(); ++i) {
        int u = order[i];
        for (int v : adj[u])
            if (v != parent[u]) parent[v] = u, depth[v] = depth[u] + 1, order.push_back(v);
    }
    for (int i = n - 1; i > 0; --i) {
        int u = order[i], p = parent[u];
        size[p] += size[u];
        if (heavy[p] < 0 || size[u] > size[heavy[p]]) heavy[p] = u;
    }
    int next = 0;
    vector<int> stack = {0};
    while (!stack.empty()) {
        int top = stack.back();
        stack.pop_back();
        for (int v = top; v >= 0; v = heavy[v]) {
            head[v] = top, pos[v] = next++;
            for (int w : adj[v])
                if (w != parent[v] && w != heavy[v]) stack.push_back(w);
        }
    }
    vector<long long> seg(2 * n, LLONG_MIN);
    for (int v = 0; v < n; ++v) seg[n + pos[v]] = values[v];
    for (int i = n - 1; i > 0; --i) seg[i] = max(seg[2 * i], seg[2 * i + 1]);
    auto range_max = [&](int lo, int hi) {
        long long best = LLONG_MIN;
        for (lo += n, hi += n + 1; lo < hi; lo >>= 1, hi >>= 1) {
            if (lo & 1) best = max(best, seg[lo++]);
            if (hi & 1) best = max(best, seg[--hi]);
        }
        return best;
    };
    vector<long long> out;
    for (auto& q : queries) {
        int a = q[1];
        if (q[0] == 0) {
            int i = pos[a] + n;
            for (seg[i] = q[2], i >>= 1; i; i >>= 1) seg[i] = max(seg[2 * i], seg[2 * i + 1]);
            continue;
        }
        int b = q[2];
        long long best = LLONG_MIN;
        while (head[a] != head[b]) {
            if (depth[head[a]] < depth[head[b]]) swap(a, b);
            best = max(best, range_max(pos[head[a]], pos[a]));
            a = parent[head[a]];
        }
        if (depth[a] > depth[b]) swap(a, b);
        out.push_back(max(best, range_max(pos[a], pos[b])));
    }
    return out;
}
