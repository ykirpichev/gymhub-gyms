#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<long long> solve(vector<vector<long long>>& ops, int d, int w, int conservative) {
    vector<vector<long long>> table(d, vector<long long>(w, 0));
    vector<size_t> col(d);
    vector<long long> out;
    for (auto& op : ops) {
        uint64_t h = mix64((uint64_t)op[1]);
        long long est = -1;
        for (int r = 0; r < d; ++r) {
            col[r] = mix64(h + (uint64_t)r) % (uint64_t)w;
            long long v = table[r][col[r]];
            if (est < 0 || v < est) est = v;
        }
        if (op[0] == 1) { out.push_back(est); continue; }
        for (int r = 0; r < d; ++r) {
            long long& cell = table[r][col[r]];
            if (conservative) cell = max(cell, est + op[2]);
            else cell += op[2];
        }
    }
    return out;
}
