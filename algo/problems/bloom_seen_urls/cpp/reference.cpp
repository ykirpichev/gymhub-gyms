#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<int> solve(vector<long long>& urls, long long m, int k) {
    vector<uint8_t> bits(m, 0);
    vector<uint64_t> pos(k);
    vector<int> dropped;
    for (size_t i = 0; i < urls.size(); ++i) {
        uint64_t h1 = mix64((uint64_t)urls[i]), h2 = mix64(h1);
        bool seen = true;
        for (int j = 0; j < k; ++j) {
            pos[j] = (h1 + (uint64_t)j * h2) % (uint64_t)m;
            if (!bits[pos[j]]) seen = false;
        }
        if (seen) dropped.push_back((int)i);
        else for (int j = 0; j < k; ++j) bits[pos[j]] = 1;
    }
    return dropped;
}
