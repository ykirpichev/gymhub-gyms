#include <algorithm>
#include <string>
#include <utility>
#include <vector>
using namespace std;

// Prefix doubling: sort suffixes by (rank of the first k chars, rank of the next k chars), double k
// until every rank is distinct. Then Kasai's algorithm: the LCP with the previous suffix in sorted
// order drops by at most one from one text position to the next.
static pair<vector<int>, vector<int>> suffix_array(const string& text) {
    int n = text.size();
    vector<int> sa(n), rank(n), tmp(n);
    for (int i = 0; i < n; ++i) sa[i] = i, rank[i] = (unsigned char)text[i];
    for (int k = 1;; k *= 2) {
        auto key = [&](int i) { return make_pair(rank[i], i + k < n ? rank[i + k] : -1); };
        sort(sa.begin(), sa.end(), [&](int a, int b) { return key(a) < key(b); });
        tmp[sa[0]] = 0;
        for (int i = 1; i < n; ++i) tmp[sa[i]] = tmp[sa[i - 1]] + (key(sa[i - 1]) < key(sa[i]));
        rank = tmp;
        if (rank[sa[n - 1]] == n - 1 || k >= n) break;
    }
    vector<int> lcp(n, 0);
    for (int i = 0, h = 0; i < n; ++i) {
        if (rank[i] == 0) {
            h = 0;
            continue;
        }
        int j = sa[rank[i] - 1];
        while (i + h < n && j + h < n && text[i + h] == text[j + h]) ++h;
        lcp[rank[i]] = h;
        if (h) --h;
    }
    return {sa, lcp};
}

// Every suffix contributes its length minus the prefix it shares with the previous suffix in
// sorted order; the largest LCP is the longest substring that occurs twice.
pair<long long, string> solve(string& text) {
    long long n = text.size();
    auto [sa, lcp] = suffix_array(text);
    long long distinct = n * (n + 1) / 2;
    int best = 0, at = 0;
    for (int i = 0; i < (int)n; ++i) {
        distinct -= lcp[i];
        if (lcp[i] > best) best = lcp[i], at = i;
    }
    return {distinct, best ? text.substr(sa[at], best) : ""};
}
