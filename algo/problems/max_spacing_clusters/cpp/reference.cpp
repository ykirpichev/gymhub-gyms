#include <algorithm>
#include <climits>
#include <functional>
#include <vector>
using namespace std;

// Array Prim over all pairs, keeping the weight of every tree edge it adds; the spacing for k
// clusters is the (k - 1)-th largest of them.
long long solve(vector<vector<int>>& points, int k) {
    int n = points.size();
    auto dist = [&](int a, int b) {
        long long dx = points[a][0] - points[b][0], dy = points[a][1] - points[b][1];
        return dx * dx + dy * dy;
    };
    vector<long long> best(n, LLONG_MAX), tree;
    vector<char> in_tree(n, 0);
    best[0] = 0;
    for (int round = 0; round < n; ++round) {
        int u = -1;
        for (int v = 0; v < n; ++v)
            if (!in_tree[v] && (u == -1 || best[v] < best[u])) u = v;
        in_tree[u] = 1;
        if (round) tree.push_back(best[u]);
        for (int v = 0; v < n; ++v)
            if (!in_tree[v]) best[v] = min(best[v], dist(u, v));
    }
    sort(tree.begin(), tree.end(), greater<long long>());
    return tree[k - 2];
}
