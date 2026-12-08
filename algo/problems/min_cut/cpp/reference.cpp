#include <algorithm>
#include <vector>
using namespace std;

struct Cut {
    long long cost;
    vector<int> links;
};

// Dinic: BFS levels in the residual graph, then blocking flow with an iterative DFS that keeps a
// per-node edge pointer. Edge e and e ^ 1 are a link and its reverse.
struct Dinic {
    int n;
    vector<int> to, head_next, head;
    vector<long long> cap;
    vector<vector<int>> adj;
    vector<int> level;
    Dinic(int n) : n(n), adj(n), level(n) {}
    void add(int u, int v, long long c) {
        adj[u].push_back(to.size()), to.push_back(v), cap.push_back(c);
        adj[v].push_back(to.size()), to.push_back(u), cap.push_back(0);
    }
    bool bfs(int src, int dst) {
        fill(level.begin(), level.end(), -1);
        level[src] = 0;
        vector<int> queue{src};
        for (size_t h = 0; h < queue.size(); ++h)
            for (int e : adj[queue[h]])
                if (cap[e] > 0 && level[to[e]] < 0) level[to[e]] = level[queue[h]] + 1, queue.push_back(to[e]);
        return level[dst] >= 0;
    }
    long long run(int src, int dst) {
        long long flow = 0;
        while (bfs(src, dst)) {
            vector<int> it(n, 0), path;
            int u = src;
            while (true) {
                if (u == dst) {
                    long long f = cap[path[0]];
                    for (int e : path) f = min(f, cap[e]);
                    for (int e : path) cap[e] -= f, cap[e ^ 1] += f;
                    flow += f;
                    path.clear();
                    u = src;
                    continue;
                }
                while (it[u] < (int)adj[u].size()) {
                    int e = adj[u][it[u]];
                    if (cap[e] > 0 && level[to[e]] == level[u] + 1) break;
                    ++it[u];
                }
                if (it[u] < (int)adj[u].size()) {
                    path.push_back(adj[u][it[u]]);
                    u = to[path.back()];
                } else {
                    if (path.empty()) break;
                    level[u] = -1;  // dead end: never enter it again in this phase
                    int e = path.back();
                    path.pop_back();
                    u = to[e ^ 1];
                    ++it[u];
                }
            }
        }
        return flow;
    }
};

// Max flow = min cut. After the last phase, `level` marks what src still reaches in the residual
// graph: the cut is every link from that side to the other.
Cut solve(int n, vector<vector<int>>& links, int src, int dst) {
    Dinic dinic(n);
    for (auto& l : links) dinic.add(l[0], l[1], l[2]);
    Cut cut{dinic.run(src, dst), {}};
    for (int i = 0; i < (int)links.size(); ++i)
        if (dinic.level[links[i][0]] >= 0 && dinic.level[links[i][1]] < 0) cut.links.push_back(i);
    return cut;
}
