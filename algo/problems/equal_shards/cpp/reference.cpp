#include <algorithm>
#include <numeric>
#include <vector>
using namespace std;

// DP over subsets: fill[mask] = how full the current shard is after placing `mask`, or -1 if
// `mask` cannot be placed shard by shard. Adding item i is allowed when it fits the shard.
bool solve(vector<int>& sizes, int k) {
    long long total = accumulate(sizes.begin(), sizes.end(), 0LL);
    if (total % k) return false;
    long long target = total / k;
    if (*max_element(sizes.begin(), sizes.end()) > target) return false;
    int n = sizes.size();
    vector<long long> fill(1 << n, -1);
    fill[0] = 0;
    for (int mask = 0; mask < (1 << n); ++mask) {
        if (fill[mask] < 0) continue;
        for (int i = 0; i < n; ++i) {
            int next = mask | (1 << i);
            if (next != mask && fill[next] < 0 && fill[mask] + sizes[i] <= target)
                fill[next] = (fill[mask] + sizes[i]) % target;
        }
    }
    return fill[(1 << n) - 1] == 0;
}
