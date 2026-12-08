#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

// Mo's algorithm: sort queries by (block of l, r alternating), slide the window, O(1) per step.
vector<int> solve(vector<int>& tokens, vector<vector<int>>& queries) {
    int n = tokens.size(), q = queries.size();
    int block = max(1, (int)(n / sqrt((double)max(1, q))));
    vector<int> order(q);
    for (int i = 0; i < q; ++i) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) {
        int ba = queries[a][0] / block, bb = queries[b][0] / block;
        if (ba != bb) return ba < bb;
        return ba % 2 == 0 ? queries[a][1] < queries[b][1] : queries[a][1] > queries[b][1];
    });
    vector<int> count(*max_element(tokens.begin(), tokens.end()) + 1, 0), out(q);
    int lo = 0, hi = -1, repeated = 0;
    auto add = [&](int t) { if (++count[t] == 2) ++repeated; };
    auto remove = [&](int t) { if (count[t]-- == 2) --repeated; };
    for (int i : order) {
        int l = queries[i][0], r = queries[i][1];
        while (hi < r) add(tokens[++hi]);
        while (lo > l) add(tokens[--lo]);
        while (hi > r) remove(tokens[hi--]);
        while (lo < l) remove(tokens[lo++]);
        out[i] = repeated;
    }
    return out;
}
