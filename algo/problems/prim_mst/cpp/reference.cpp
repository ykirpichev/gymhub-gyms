#include <climits>
#include <cstdlib>
#include <vector>
using namespace std;

// Array Prim for a complete graph: best[v] is the cheapest cable from v into the tree. Each round
// takes the cheapest outside rack and lowers best[] through it. O(n^2) time, O(n) memory.
long long solve(vector<vector<int>>& points) {
    int n = points.size();
    vector<long long> best(n, LLONG_MAX);
    vector<char> in_tree(n, 0);
    best[0] = 0;
    long long total = 0;
    for (int round = 0; round < n; ++round) {
        int u = -1;
        for (int v = 0; v < n; ++v)
            if (!in_tree[v] && (u == -1 || best[v] < best[u])) u = v;
        in_tree[u] = 1;
        total += best[u];
        for (int v = 0; v < n; ++v) {
            if (in_tree[v]) continue;
            long long d = llabs((long long)points[u][0] - points[v][0]) + llabs((long long)points[u][1] - points[v][1]);
            if (d < best[v]) best[v] = d;
        }
    }
    return total;
}
