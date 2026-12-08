#include <algorithm>
#include <vector>
using namespace std;

// Centroid decomposition: count pairs through each centroid, minus pairs inside one branch.
long long solve(int n, vector<vector<int>>& edges, int k) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), adj[e[1]].push_back(e[0]);
    vector<char> removed(n, 0);
    vector<int> size(n), parent(n), dist(n), mark(n, -1);
    auto pairs_within = [&](vector<int>& d) {
        sort(d.begin(), d.end());
        long long count = 0;
        for (int i = 0, j = (int)d.size() - 1; i < j;) {
            if (d[i] + d[j] <= k) count += j - i, ++i;
            else --j;
        }
        return count;
    };
    long long total = 0;
    vector<int> pieces = {0}, order;
    int stamp = 0;
    while (!pieces.empty()) {
        int root = pieces.back();
        pieces.pop_back();
        order.assign(1, root);
        parent[root] = -1;
        for (size_t i = 0; i < order.size(); ++i)
            for (int v : adj[order[i]])
                if (!removed[v] && v != parent[order[i]]) parent[v] = order[i], order.push_back(v);
        for (int i = order.size() - 1; i >= 0; --i) {
            int u = order[i];
            size[u] = 1;
            for (int v : adj[u])
                if (!removed[v] && v != parent[u]) size[u] += size[v];
        }
        int half = order.size() / 2, c = root;
        for (bool moved = true; moved;) {
            moved = false;
            for (int v : adj[c])
                if (!removed[v] && v != parent[c] && size[v] > half) { c = v, moved = true; break; }
        }
        vector<int> everything = {0};
        for (int v : adj[c]) {
            if (removed[v]) continue;
            vector<int> branch, frontier = {v};
            ++stamp;
            mark[c] = mark[v] = stamp;
            for (int d = 1; !frontier.empty() && d <= k; ++d) {
                vector<int> next;
                for (int u : frontier) {
                    branch.push_back(d);
                    for (int w : adj[u])
                        if (!removed[w] && mark[w] != stamp) mark[w] = stamp, next.push_back(w);
                }
                frontier.swap(next);
            }
            total -= pairs_within(branch);
            everything.insert(everything.end(), branch.begin(), branch.end());
        }
        total += pairs_within(everything);
        removed[c] = 1;
        for (int v : adj[c])
            if (!removed[v]) pieces.push_back(v);
    }
    return total;
}
