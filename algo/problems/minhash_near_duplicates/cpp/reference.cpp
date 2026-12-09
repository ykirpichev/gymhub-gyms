#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;

static inline uint64_t mix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

vector<vector<int>> solve(vector<vector<long long>>& docs, int b, int r, int min_agree) {
    int n = docs.size(), k = b * r;
    vector<uint64_t> salt(k);
    for (int i = 0; i < k; ++i) salt[i] = mix64(i);
    vector<vector<uint64_t>> sig(n, vector<uint64_t>(k, UINT64_MAX));
    for (int d = 0; d < n; ++d) {
        vector<long long> toks = docs[d];
        sort(toks.begin(), toks.end());
        toks.erase(unique(toks.begin(), toks.end()), toks.end());
        for (long long t : toks) {
            uint64_t h = mix64((uint64_t)t);
            for (int i = 0; i < k; ++i) sig[d][i] = min(sig[d][i], h ^ salt[i]);
        }
    }
    vector<pair<int, int>> cand;
    vector<int> order(n);
    for (int band = 0; band < b; ++band) {
        for (int d = 0; d < n; ++d) order[d] = d;
        auto key_less = [&](int x, int y) {
            return lexicographical_compare(sig[x].begin() + band * r, sig[x].begin() + (band + 1) * r,
                                           sig[y].begin() + band * r, sig[y].begin() + (band + 1) * r);
        };
        sort(order.begin(), order.end(), [&](int x, int y) { return key_less(x, y) || (!key_less(y, x) && x < y); });
        for (int s = 0; s < n;) {
            int e = s + 1;
            while (e < n && !key_less(order[s], order[e])) ++e;
            for (int x = s; x < e; ++x)
                for (int y = x + 1; y < e; ++y) cand.push_back({order[x], order[y]});
            s = e;
        }
    }
    sort(cand.begin(), cand.end());
    cand.erase(unique(cand.begin(), cand.end()), cand.end());
    vector<vector<int>> out;
    for (auto [a, c] : cand) {
        int agree = 0;
        for (int i = 0; i < k; ++i) agree += sig[a][i] == sig[c][i];
        if (agree >= min_agree) out.push_back({a, c});
    }
    return out;
}
