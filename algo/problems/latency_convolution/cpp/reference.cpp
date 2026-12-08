#include <utility>
#include <vector>
using namespace std;

// Number-theoretic transform modulo 998244353 (primitive root 3).
static const long long MOD = 998244353, ROOT = 3;

static long long power(long long base, long long e) {
    long long r = 1;
    base %= MOD;
    for (; e; e >>= 1, base = base * base % MOD)
        if (e & 1) r = r * base % MOD;
    return r;
}

static void transform(vector<long long>& a, bool invert) {
    int n = a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        long long w = power(ROOT, (MOD - 1) / len);
        if (invert) w = power(w, MOD - 2);
        int half = len / 2;
        vector<long long> pw(half, 1);
        for (int k = 1; k < half; ++k) pw[k] = pw[k - 1] * w % MOD;
        for (int s = 0; s < n; s += len)
            for (int k = 0; k < half; ++k) {
                long long u = a[s + k], v = a[s + k + half] * pw[k] % MOD;
                a[s + k] = u + v < MOD ? u + v : u + v - MOD;
                a[s + k + half] = u - v >= 0 ? u - v : u - v + MOD;
            }
    }
    if (invert) {
        long long inv = power(n, MOD - 2);
        for (auto& x : a) x = x * inv % MOD;
    }
}

vector<long long> solve(vector<long long>& a, vector<long long>& b) {
    int need = a.size() + b.size() - 1, size = 1;
    while (size < need) size <<= 1;
    vector<long long> fa(a), fb(b);
    fa.resize(size), fb.resize(size);
    transform(fa, false), transform(fb, false);
    for (int i = 0; i < size; ++i) fa[i] = fa[i] * fb[i] % MOD;
    transform(fa, true);
    fa.resize(need);
    return fa;
}
