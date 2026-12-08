#include <algorithm>
#include <deque>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Topological order (Kahn) over op indices; each op starts when its latest dependency finishes.
// `via` remembers which dependency set the start (the smallest name on ties), to walk the path back.
pair<long long, vector<string>> solve(vector<tuple<string, int, vector<string>>>& ops) {
    int n = ops.size();
    unordered_map<string, int> id;
    for (int i = 0; i < n; ++i) id[get<0>(ops[i])] = i;
    vector<vector<int>> deps(n), users(n);
    vector<int> waiting(n);
    for (int i = 0; i < n; ++i) {
        for (auto& d : get<2>(ops[i])) {
            auto it = id.find(d);
            if (it == id.end()) return {-1, {}};
            deps[i].push_back(it->second);
            users[it->second].push_back(i);
        }
        waiting[i] = deps[i].size();
    }
    deque<int> ready;
    for (int i = 0; i < n; ++i)
        if (waiting[i] == 0) ready.push_back(i);
    vector<long long> finish(n, 0);
    vector<int> via(n, -1);
    int done = 0;
    while (!ready.empty()) {
        int op = ready.front();
        ready.pop_front();
        ++done;
        long long start = 0;
        for (int d : deps[op]) start = max(start, finish[d]);
        for (int d : deps[op])
            if (finish[d] == start && (via[op] == -1 || get<0>(ops[d]) < get<0>(ops[via[op]]))) via[op] = d;
        finish[op] = start + get<1>(ops[op]);
        for (int u : users[op])
            if (--waiting[u] == 0) ready.push_back(u);
    }
    if (done < n) return {-1, {}};
    if (n == 0) return {0, {}};
    long long makespan = *max_element(finish.begin(), finish.end());
    int node = -1;
    for (int i = 0; i < n; ++i)
        if (finish[i] == makespan && (node == -1 || get<0>(ops[i]) < get<0>(ops[node]))) node = i;
    vector<string> path;
    for (; node != -1; node = via[node]) path.push_back(get<0>(ops[node]));
    reverse(path.begin(), path.end());
    return {makespan, path};
}
