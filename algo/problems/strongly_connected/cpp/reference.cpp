#include <algorithm>
#include <vector>
using namespace std;

// Iterative Tarjan: index = discovery order, low = smallest index reachable through the DFS
// subtree plus one back edge to a node still on the stack. A node with low == index roots a
// component: pop the stack down to it. Components come out in reverse topological order.
static vector<int> tarjan(int n, const vector<vector<int>>& adj, int& count) {
    vector<int> index(n, -1), low(n, 0), comp(n, -1), pos(n, 0), stack, frames;
    vector<char> on_stack(n, 0);
    int counter = 0;
    count = 0;
    for (int start = 0; start < n; ++start) {
        if (index[start] != -1) continue;
        index[start] = low[start] = counter++;
        stack.push_back(start);
        on_stack[start] = 1;
        frames.push_back(start);
        while (!frames.empty()) {
            int u = frames.back();
            if (pos[u] < (int)adj[u].size()) {
                int v = adj[u][pos[u]++];
                if (index[v] == -1) {
                    index[v] = low[v] = counter++;
                    stack.push_back(v);
                    on_stack[v] = 1;
                    frames.push_back(v);
                } else if (on_stack[v] && index[v] < low[u]) {
                    low[u] = index[v];
                }
            } else {
                frames.pop_back();
                if (!frames.empty() && low[u] < low[frames.back()]) low[frames.back()] = low[u];
                if (low[u] == index[u]) {
                    while (true) {
                        int w = stack.back();
                        stack.pop_back();
                        on_stack[w] = 0;
                        comp[w] = count;
                        if (w == u) break;
                    }
                    ++count;
                }
            }
        }
    }
    return comp;
}

vector<vector<int>> solve(int n, vector<vector<int>>& edges) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]);
    int count;
    vector<int> comp = tarjan(n, adj, count);
    vector<vector<int>> comps(count);
    for (int v = 0; v < n; ++v) comps[comp[v]].push_back(v);  // each comes out sorted
    sort(comps.begin(), comps.end());
    return comps;
}
