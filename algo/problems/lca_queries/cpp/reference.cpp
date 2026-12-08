#include <vector>
using namespace std;

// Binary lifting: up[k][v] is the 2^k-th ancestor of v. Lift the deeper node to the same depth,
// then lift both while their ancestors differ; the parent of where they stop is the LCA.
vector<int> solve(vector<int>& parent, vector<vector<int>>& queries) {
    int n = parent.size(), root = 0;
    vector<vector<int>> children(n);
    for (int v = 0; v < n; ++v) {
        if (parent[v] == -1) root = v;
        else children[parent[v]].push_back(v);
    }
    vector<int> depth(n, 0), order{root};
    for (size_t h = 0; h < order.size(); ++h)
        for (int c : children[order[h]]) depth[c] = depth[order[h]] + 1, order.push_back(c);
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<vector<int>> up(levels, vector<int>(n));
    for (int v = 0; v < n; ++v) up[0][v] = parent[v] == -1 ? root : parent[v];
    for (int k = 1; k < levels; ++k)
        for (int v = 0; v < n; ++v) up[k][v] = up[k - 1][up[k - 1][v]];
    vector<int> answers;
    answers.reserve(queries.size());
    for (auto& q : queries) {
        int a = q[0], b = q[1];
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) a = up[k][a], b = up[k][b];
            a = up[0][a];
        }
        answers.push_back(a);
    }
    return answers;
}
