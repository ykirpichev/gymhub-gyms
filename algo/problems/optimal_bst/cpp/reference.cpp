#include <climits>
#include <vector>
using namespace std;

// cost[i][j]: best total for keys i..j-1. Fill by interval length; try every root.
long long solve(vector<int>& freq) {
    int n = freq.size();
    vector<long long> prefix(n + 1, 0);
    for (int i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + freq[i];
    vector<vector<long long>> cost(n + 1, vector<long long>(n + 1, 0));
    for (int length = 1; length <= n; ++length)
        for (int i = 0; i + length <= n; ++i) {
            int j = i + length;
            long long best = LLONG_MAX;
            for (int r = i; r < j; ++r) best = min(best, cost[i][r] + cost[r + 1][j]);
            cost[i][j] = best + prefix[j] - prefix[i];
        }
    return cost[0][n];
}
