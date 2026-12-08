#include <string>
#include <vector>
using namespace std;

// Karatsuba on base-10^4 limbs, least significant first; carries only once, at the end.
static const long long BASE = 10000;

static vector<long long> multiply(const vector<long long>& x, const vector<long long>& y) {
    size_t n = x.size();
    vector<long long> out(2 * n, 0);
    if (n <= 32) {
        for (size_t i = 0; i < n; ++i)
            if (x[i])
                for (size_t j = 0; j < n; ++j) out[i + j] += x[i] * y[j];
        return out;
    }
    size_t h = n / 2, m = n - h;
    vector<long long> x0(x.begin(), x.begin() + h), x1(x.begin() + h, x.end());
    vector<long long> y0(y.begin(), y.begin() + h), y1(y.begin() + h, y.end());
    vector<long long> z0 = multiply(x0, y0), z2 = multiply(x1, y1);
    vector<long long> xs(x1), ys(y1);
    for (size_t i = 0; i < h; ++i) xs[i] += x0[i], ys[i] += y0[i];
    vector<long long> z1 = multiply(xs, ys);
    for (size_t i = 0; i < z0.size(); ++i) out[i] += z0[i], z1[i] -= z0[i];
    for (size_t i = 0; i < z2.size(); ++i) out[i + 2 * h] += z2[i], z1[i] -= z2[i];
    for (size_t i = 0; i < 2 * m; ++i) out[i + h] += z1[i];
    return out;
}

static vector<long long> limbs(const string& s, size_t n) {
    vector<long long> out(n, 0);
    size_t k = 0;
    for (long long end = s.size(); end > 0; end -= 4, ++k) {
        long long start = end >= 4 ? end - 4 : 0;
        out[k] = stoll(s.substr(start, end - start));
    }
    return out;
}

string solve(string& a, string& b) {
    size_t n = max((a.size() + 3) / 4, (b.size() + 3) / 4);
    vector<long long> c = multiply(limbs(a, n), limbs(b, n));
    long long carry = 0;
    for (auto& v : c) {
        carry += v;
        v = carry % BASE;
        carry /= BASE;
    }
    while (carry) c.push_back(carry % BASE), carry /= BASE;
    while (c.size() > 1 && c.back() == 0) c.pop_back();
    string out = to_string(c.back());
    char buf[8];
    for (size_t i = c.size() - 1; i-- > 0;) {
        snprintf(buf, sizeof buf, "%04lld", c[i]);
        out += buf;
    }
    return out;
}
