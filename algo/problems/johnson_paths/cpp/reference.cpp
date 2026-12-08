#include <climits>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <vector>
using namespace std;

// Johnson: potentials from Bellman-Ford with a virtual source, then Dijkstra per distinct query source.
vector<optional<long long>> solve(int n, vector<vector<int>>& edges, vector<vector<int>>& queries) {
    vector<long long> h(n, 0);
    bool settled = false;
    for (int round = 0; round <= n && !settled; ++round) {
        settled = true;
        for (auto& e : edges)
            if (h[e[0]] + e[2] < h[e[1]]) h[e[1]] = h[e[0]] + e[2], settled = false;
    }
    if (!settled) return {};
    vector<vector<pair<int, long long>>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back({e[1], e[2] + h[e[0]] - h[e[1]]});
    const long long INF = LLONG_MAX;
    map<int, vector<long long>> cache;
    vector<optional<long long>> out;
    for (auto& q : queries) {
        int s = q[0], t = q[1];
        auto it = cache.find(s);
        if (it == cache.end()) {
            vector<long long> dist(n, INF);
            priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> heap;
            dist[s] = 0;
            heap.push({0, s});
            while (!heap.empty()) {
                auto [d, u] = heap.top();
                heap.pop();
                if (d > dist[u]) continue;
                for (auto [v, w] : adj[u])
                    if (d + w < dist[v]) dist[v] = d + w, heap.push({dist[v], v});
            }
            it = cache.emplace(s, move(dist)).first;
        }
        long long d = it->second[t];
        out.push_back(d == INF ? optional<long long>() : optional<long long>(d - h[s] + h[t]));
    }
    return out;
}
