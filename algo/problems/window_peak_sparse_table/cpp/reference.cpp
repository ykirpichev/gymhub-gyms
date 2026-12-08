#include <algorithm>
#include <vector>
using namespace std;

// table[k][i] = max of mem[i .. i + 2^k - 1]. A query [l, r] is covered by two overlapping blocks
// of length 2^k with 2^k <= r - l + 1 < 2^(k+1): O(1) per query after O(n log n) building.
vector<long long> solve(vector<long long>& mem, vector<vector<int>>& queries) {
    int n = mem.size();
    vector<vector<long long>> table{mem};
    for (int half = 1; 2 * half <= n; half *= 2) {
        const vector<long long>& prev = table.back();
        vector<long long> row(n - 2 * half + 1);
        for (size_t i = 0; i < row.size(); ++i) row[i] = max(prev[i], prev[i + half]);
        table.push_back(move(row));
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int l = q[0], r = q[1], k = 31 - __builtin_clz(r - l + 1);
        out.push_back(max(table[k][l], table[k][r - (1 << k) + 1]));
    }
    return out;
}
