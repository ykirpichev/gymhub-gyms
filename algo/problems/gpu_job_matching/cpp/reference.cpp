#include <algorithm>
#include <vector>
using namespace std;

// Hopcroft-Karp: BFS layers from every free left node, then augment along layered paths with an
// iterative DFS (no recursion). O(E sqrt(V)).
static int hopcroft_karp(int left, int right, const vector<vector<int>>& adj) {
    vector<int> match_left(left, -1), match_right(right, -1);
    for (int u = 0; u < left; ++u)  // greedy start
        for (int v : adj[u])
            if (match_right[v] == -1) {
                match_left[u] = v, match_right[v] = u;
                break;
            }
    const int INF = 1 << 30;
    vector<int> dist(left), it(left), stack;
    while (true) {
        vector<int> queue;
        for (int u = 0; u < left; ++u) {
            dist[u] = match_left[u] == -1 ? 0 : INF;
            if (dist[u] == 0) queue.push_back(u);
        }
        bool found = false;
        for (size_t head = 0; head < queue.size(); ++head) {
            int u = queue[head];
            for (int v : adj[u]) {
                int w = match_right[v];
                if (w == -1) found = true;
                else if (dist[w] == INF) dist[w] = dist[u] + 1, queue.push_back(w);
            }
        }
        if (!found) break;
        fill(it.begin(), it.end(), 0);
        for (int start = 0; start < left; ++start) {
            if (match_left[start] != -1) continue;
            stack.assign(1, start);
            while (!stack.empty()) {
                int u = stack.back();
                if (it[u] == (int)adj[u].size()) {
                    dist[u] = INF;
                    stack.pop_back();
                    continue;
                }
                int v = adj[u][it[u]++];
                int w = match_right[v];
                if (w == -1) {  // flip the whole path on the stack
                    for (int x : stack) {
                        int y = adj[x][it[x] - 1];
                        match_left[x] = y, match_right[y] = x;
                    }
                    break;
                }
                if (dist[w] == dist[u] + 1) stack.push_back(w);
            }
        }
    }
    int size = 0;
    for (int v : match_left) size += v != -1;
    return size;
}

int solve(int jobs, int gpus, vector<vector<int>>& fits) {
    vector<vector<int>> adj(jobs);
    for (auto& f : fits) adj[f[0]].push_back(f[1]);
    return hopcroft_karp(jobs, gpus, adj);
}
