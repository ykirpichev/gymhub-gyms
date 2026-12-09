#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<double> solve(vector<long long>& items, int p, vector<int>& checkpoints) {
    int m = 1 << p;
    double alpha = 0.7213 / (1 + 1.079 / m);
    vector<int> reg(m, 0);
    double harmonic = m;
    int zeros = m;
    size_t ci = 0;
    vector<double> out;
    for (size_t i = 0; i < items.size(); ++i) {
        uint64_t h = mix64((uint64_t)items[i]);
        uint64_t idx = h >> (64 - p), rest = h << p;
        int lz = rest == 0 ? 64 : __builtin_clzll(rest);
        int rho = (lz < 64 - p ? lz : 64 - p) + 1;
        if (rho > reg[idx]) {
            if (reg[idx] == 0) --zeros;
            harmonic += ldexp(1.0, -rho) - ldexp(1.0, -reg[idx]);
            reg[idx] = rho;
        }
        while (ci < checkpoints.size() && checkpoints[ci] == (int)i) {
            double raw = alpha * m * m / harmonic;
            out.push_back(raw <= 2.5 * m && zeros > 0 ? m * log((double)m / zeros) : raw);
            ++ci;
        }
    }
    return out;
}
