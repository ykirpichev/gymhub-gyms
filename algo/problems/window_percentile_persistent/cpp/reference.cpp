#include <algorithm>
#include <vector>
using namespace std;

// A persistent segment tree over value ranks: version i counts the first i values. The counts of
// latency[l..r] in any rank range are version r+1 minus version l, so walk both trees down,
// going left while the k-th value is there.
vector<long long> solve(vector<long long>& latency, vector<vector<int>>& queries) {
    vector<long long> values(latency);
    sort(values.begin(), values.end());
    values.erase(unique(values.begin(), values.end()), values.end());
    int m = values.size();
    vector<int> left{0}, right{0}, cnt{0}, roots{0};
    auto clone = [&](int node) {
        left.push_back(left[node]), right.push_back(right[node]), cnt.push_back(cnt[node] + 1);
        return (int)cnt.size() - 1;
    };
    for (long long v : latency) {
        int x = lower_bound(values.begin(), values.end(), v) - values.begin();
        int prev = roots.back(), root = clone(prev), node = root, lo = 0, hi = m - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (x <= mid) {
                int child = clone(left[prev]);
                left[node] = child, prev = left[prev], node = child, hi = mid;
            } else {
                int child = clone(right[prev]);
                right[node] = child, prev = right[prev], node = child, lo = mid + 1;
            }
        }
        roots.push_back(root);
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int a = roots[q[0]], b = roots[q[1] + 1], k = q[2], lo = 0, hi = m - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2, c = cnt[left[b]] - cnt[left[a]];
            if (k <= c) a = left[a], b = left[b], hi = mid;
            else k -= c, a = right[a], b = right[b], lo = mid + 1;
        }
        out.push_back(values[lo]);
    }
    return out;
}
