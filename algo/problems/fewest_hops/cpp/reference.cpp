#include <algorithm>
#include <vector>
using namespace std;

// BFS by levels without a queue: [.., end] is reachable in `hops` hops; far is the next level's end.
int solve(vector<int>& reach) {
    int n = reach.size(), hops = 0;
    long long end = 0, far = 0;
    for (int i = 0; i < n - 1; ++i) {
        far = max(far, (long long)i + reach[i]);
        if (i == end) {
            if (far <= i) return -1;
            ++hops;
            end = far;
            if (end >= n - 1) return hops;
        }
    }
    return hops;
}
