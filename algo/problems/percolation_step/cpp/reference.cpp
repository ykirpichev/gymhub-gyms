#include <numeric>
#include <utility>
#include <vector>
using namespace std;

// Union-find over the cells plus two virtual sites, TOP (n*n) and BOTTOM (n*n + 1).
int solve(int n, vector<vector<int>>& opens) {
    int top = n * n, bottom = n * n + 1;
    vector<int> parent(n * n + 2), size(n * n + 2, 1);
    iota(parent.begin(), parent.end(), 0);
    vector<char> is_open(n * n, 0);
    auto find = [&](int x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a), b = find(b);
        if (a == b) return;
        if (size[a] < size[b]) swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    };
    for (int step = 0; step < (int)opens.size(); ++step) {
        int r = opens[step][0], c = opens[step][1], cell = r * n + c;
        is_open[cell] = 1;
        if (r == 0) unite(cell, top);
        if (r == n - 1) unite(cell, bottom);
        if (r > 0 && is_open[cell - n]) unite(cell, cell - n);
        if (r < n - 1 && is_open[cell + n]) unite(cell, cell + n);
        if (c > 0 && is_open[cell - 1]) unite(cell, cell - 1);
        if (c < n - 1 && is_open[cell + 1]) unite(cell, cell + 1);
        if (find(top) == find(bottom)) return step + 1;
    }
    return -1;
}
