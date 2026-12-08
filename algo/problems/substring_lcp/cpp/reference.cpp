#include <chrono>
#include <random>
#include <string>
#include <vector>
using namespace std;

// Rolling hash modulo 2^61 - 1 with a random base; binary search the common-prefix length per query.
typedef unsigned long long u64;
static const u64 MOD = (1ULL << 61) - 1;

static u64 mul(u64 a, u64 b) {
    __uint128_t c = (__uint128_t)a * b;
    u64 r = (u64)(c & MOD) + (u64)(c >> 61);
    return r >= MOD ? r - MOD : r;
}

vector<int> solve(string& text, vector<vector<int>>& queries) {
    int n = text.size();
    mt19937_64 rng(chrono::steady_clock::now().time_since_epoch().count());
    u64 base = rng() % (MOD - 100000) + 100000;
    vector<u64> h(n + 1, 0), pw(n + 1, 1);
    for (int i = 0; i < n; ++i) {
        h[i + 1] = (mul(h[i], base) + (unsigned char)text[i]) % MOD;
        pw[i + 1] = mul(pw[i], base);
    }
    auto span = [&](int i, int len) { return (h[i + len] + MOD - mul(h[i], pw[len])) % MOD; };
    vector<int> out;
    for (auto& q : queries) {
        int a = q[0], b = q[1], lo = 0, hi = n - max(a, b);
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (span(a, mid) == span(b, mid)) lo = mid;
            else hi = mid - 1;
        }
        out.push_back(lo);
    }
    return out;
}
