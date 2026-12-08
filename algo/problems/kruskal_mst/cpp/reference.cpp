#include <algorithm>
#include <numeric>
#include <vector>
using namespace std;

// Kruskal: edges by weight, union-find to skip edges inside a component.
long long solve(int n, vector<vector<int>>& edges) {
    vector<int> order(edges.size());
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return edges[a][2] < edges[b][2]; });
    vector<int> parent(n), size(n, 1);
    iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    long long total = 0;
    int taken = 0;
    for (int e : order) {
        if (taken == n - 1) break;
        int ru = find(edges[e][0]), rv = find(edges[e][1]);
        if (ru == rv) continue;
        if (size[ru] < size[rv]) swap(ru, rv);
        parent[rv] = ru;
        size[ru] += size[rv];
        total += edges[e][2];
        ++taken;
    }
    return taken == n - 1 ? total : -1;
}
