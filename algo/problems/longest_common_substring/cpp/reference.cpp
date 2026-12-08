#include <algorithm>
#include <array>
#include <string>
#include <vector>
using namespace std;

// Ukkonen's online suffix tree of a + '#' + b + '$', then the deepest node with leaves from both strings.
int solve(string& a, string& b) {
    string s = a + "#" + b + "$";
    int n = s.size(), INF = n;
    auto code = [](char c) { return c == '#' ? 26 : c == '$' ? 27 : c - 'a'; };
    vector<int> start = {-1}, end = {-1}, link = {0};
    vector<array<int, 28>> kids(1);
    kids[0].fill(-1);
    auto node = [&](int st, int en) {
        start.push_back(st), end.push_back(en), link.push_back(0);
        kids.emplace_back();
        kids.back().fill(-1);
        return (int)start.size() - 1;
    };
    int active = 0, edge = 0, length = 0, remainder = 0;
    for (int pos = 0; pos < n; ++pos) {
        int c = code(s[pos]);
        ++remainder;
        int last = 0;
        while (remainder) {
            if (length == 0) edge = pos;
            int e = code(s[edge]), nxt = kids[active][e];
            if (nxt == -1) {
                int leaf = node(pos, INF);
                kids[active][e] = leaf;
                if (last) link[last] = active, last = 0;
            } else {
                int span = min(end[nxt], pos + 1) - start[nxt];
                if (length >= span) {
                    edge += span, length -= span, active = nxt;
                    continue;
                }
                if (code(s[start[nxt] + length]) == c) {
                    if (last) link[last] = active;
                    ++length;
                    break;
                }
                int split = node(start[nxt], start[nxt] + length);
                kids[active][e] = split;
                int leaf = node(pos, INF);
                kids[split][c] = leaf;
                start[nxt] += length;
                kids[split][code(s[start[nxt]])] = nxt;
                if (last) link[last] = split;
                last = split;
            }
            --remainder;
            if (active == 0 && length > 0) --length, edge = pos - remainder + 1;
            else if (active != 0) active = link[active];
        }
    }
    int m = start.size(), sep = a.size(), best = 0;
    vector<int> depth(m, 0), order, stack = {0}, side(m, 0);
    while (!stack.empty()) {
        int v = stack.back();
        stack.pop_back();
        order.push_back(v);
        for (int u : kids[v])
            if (u != -1) depth[u] = depth[v] + min(end[u], n) - start[u], stack.push_back(u);
    }
    for (int i = m - 1; i >= 0; --i) {
        int v = order[i];
        bool leaf = true;
        for (int u : kids[v])
            if (u != -1) leaf = false, side[v] |= side[u];
        if (leaf) side[v] = n - depth[v] <= sep ? 1 : 2;
        else if (side[v] == 3) best = max(best, depth[v]);
    }
    return best;
}
