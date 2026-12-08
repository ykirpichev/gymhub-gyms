#include <climits>
#include <vector>
using namespace std;

// Stoer-Wagner: n-1 phases of maximum-adjacency ordering; the last rack of a phase alone is a cut candidate,
// then it is merged into the second to last.
long long solve(int n, vector<vector<int>>& links) {
    vector<vector<long long>> cap(n, vector<long long>(n, 0));
    for (auto& l : links)
        if (l[0] != l[1]) cap[l[0]][l[1]] += l[2], cap[l[1]][l[0]] += l[2];
    vector<int> alive(n);
    for (int i = 0; i < n; ++i) alive[i] = i;
    long long best = LLONG_MAX;
    while (alive.size() > 1) {
        int m = alive.size();
        vector<long long> tight(m, 0);
        vector<char> added(m, 0);
        int prev = -1, last = -1;
        long long weight = 0;
        for (int round = 0; round < m; ++round) {
            int pick = -1;
            for (int i = 0; i < m; ++i)
                if (!added[i] && (pick == -1 || tight[i] > tight[pick])) pick = i;
            added[pick] = 1;
            weight = tight[pick];
            prev = last, last = pick;
            for (int i = 0; i < m; ++i)
                if (!added[i]) tight[i] += cap[alive[pick]][alive[i]];
        }
        best = min(best, weight);
        int s = alive[prev], t = alive[last];
        for (int u : alive) cap[s][u] += cap[t][u], cap[u][s] = cap[s][u];
        cap[s][s] = 0;
        alive.erase(alive.begin() + last);
    }
    return best;
}
