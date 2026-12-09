#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<int> solve(vector<int>& items, int k, long long seed) {
    vector<int> sample;
    for (size_t i = 0; i < items.size(); ++i) {
        if ((long long)i < k) {
            sample.push_back(items[i]);
        } else {
            uint64_t j = mix64((uint64_t)seed + i) % (uint64_t)(i + 1);
            if (j < (uint64_t)k) sample[j] = items[i];
        }
    }
    return sample;
}
