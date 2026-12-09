#include <cstdint>
#include <map>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<long long> solve(vector<vector<long long>>& ops, int v) {
    map<uint64_t, long long> ring;
    vector<long long> out;
    for (auto& op : ops) {
        uint64_t u = (uint64_t)op[1];
        if (op[0] == 0) {
            for (int j = 0; j < v; ++j) ring[mix64(u * 1024 + j)] = op[1];
        } else if (op[0] == 1) {
            for (int j = 0; j < v; ++j) ring.erase(mix64(u * 1024 + j));
        } else if (ring.empty()) {
            out.push_back(-1);
        } else {
            auto it = ring.lower_bound(mix64(u));
            if (it == ring.end()) it = ring.begin();
            out.push_back(it->second);
        }
    }
    return out;
}
