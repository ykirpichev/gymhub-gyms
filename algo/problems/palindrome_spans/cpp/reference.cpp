#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Manacher: d1 (odd centres) and d2 (even centres) from mirrored radii inside the right-most palindrome.
vector<long long> solve(string& s) {
    int n = s.size();
    vector<int> d1(n), d2(n);
    for (int i = 0, l = 0, r = -1; i < n; ++i) {
        int k = i > r ? 1 : min(d1[l + r - i], r - i + 1);
        while (i - k >= 0 && i + k < n && s[i - k] == s[i + k]) ++k;
        d1[i] = k;
        if (i + k - 1 > r) l = i - k + 1, r = i + k - 1;
    }
    for (int i = 0, l = 0, r = -1; i < n; ++i) {
        int k = i > r ? 0 : min(d2[l + r - i + 1], r - i + 1);
        while (i - k - 1 >= 0 && i + k < n && s[i - k - 1] == s[i + k]) ++k;
        d2[i] = k;
        if (i + k - 1 > r) l = i - k, r = i + k - 1;
    }
    long long count = 0;
    int best_len = 0, best_start = 0;
    for (int i = 0; i < n; ++i) {
        count += d1[i] + d2[i];
        int cands[2][2] = {{2 * d1[i] - 1, i - d1[i] + 1}, {2 * d2[i], i - d2[i]}};
        for (auto& c : cands)
            if (c[0] > best_len || (c[0] == best_len && c[1] < best_start)) best_len = c[0], best_start = c[1];
    }
    return {count, best_start, best_len};
}
