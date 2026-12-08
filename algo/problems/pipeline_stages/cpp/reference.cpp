#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
using namespace std;

static int stages_needed(const vector<int>& costs, long long limit) {
    int count = 1;
    long long load = 0;
    for (int c : costs) {
        if (load + c > limit) {
            ++count;
            load = 0;
        }
        load += c;
    }
    return count;
}

// Binary search the bottleneck, then front-load: each stage takes as many layers as fit,
// leaving one layer for every later stage.
pair<long long, vector<int>> solve(vector<int>& costs, int stages) {
    long long lo = *max_element(costs.begin(), costs.end());
    long long hi = accumulate(costs.begin(), costs.end(), 0LL);
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (stages_needed(costs, mid) <= stages) hi = mid;
        else lo = mid + 1;
    }
    vector<int> sizes;
    int n = costs.size(), i = 0;
    for (int s = 0; s < stages; ++s) {
        int later = stages - s - 1, j = i;
        long long load = 0;
        while (j < n - later && load + costs[j] <= lo) load += costs[j++];
        sizes.push_back(j - i);
        i = j;
    }
    return {lo, sizes};
}
