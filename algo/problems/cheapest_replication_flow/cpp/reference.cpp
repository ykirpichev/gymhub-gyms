#include <algorithm>
#include <climits>
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Successive shortest paths: Dijkstra on reduced costs with Johnson potentials.
vector<long long> solve(int n, vector<vector<int>>& links, int source, int sink, long long need) {
    vector<int> to;
    vector<long long> cap, cost;
    vector<vector<int>> adj(n);
    for (auto& l : links) {
        adj[l[0]].push_back(to.size()), to.push_back(l[1]), cap.push_back(l[2]), cost.push_back(l[3]);
        adj[l[1]].push_back(to.size()), to.push_back(l[0]), cap.push_back(0), cost.push_back(-l[3]);
    }
    const long long INF = LLONG_MAX / 4;
    vector<long long> potential(n, 0), dist(n);
    vector<int> via(n);
    long long flow = 0, total = 0;
    while (flow < need) {
        fill(dist.begin(), dist.end(), INF);
        dist[source] = 0;
        priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> heap;
        heap.push({0, source});
        while (!heap.empty()) {
            auto [d, u] = heap.top();
            heap.pop();
            if (d > dist[u]) continue;
            for (int e : adj[u]) {
                if (!cap[e]) continue;
                int v = to[e];
                long long nd = d + cost[e] + potential[u] - potential[v];
                if (nd < dist[v]) dist[v] = nd, via[v] = e, heap.push({nd, v});
            }
        }
        if (dist[sink] >= INF) break;
        for (int v = 0; v < n; ++v)
            if (dist[v] < INF) potential[v] += dist[v];
        long long push = need - flow;
        for (int v = sink; v != source; v = to[via[v] ^ 1]) push = min(push, cap[via[v]]);
        for (int v = sink; v != source; v = to[via[v] ^ 1]) cap[via[v]] -= push, cap[via[v] ^ 1] += push;
        flow += push;
        total += push * (potential[sink] - potential[source]);
    }
    return {flow, total};
}
