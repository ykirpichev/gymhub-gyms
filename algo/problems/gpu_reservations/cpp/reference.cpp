#include <vector>
using namespace std;

// Difference array: +gpus at start, -gpus at end; a running sum gives each day's usage.
vector<long long> solve(int days, vector<vector<int>>& reservations) {
    vector<long long> diff(days + 1, 0);
    for (auto& r : reservations) {
        diff[r[0]] += r[2];
        diff[r[1]] -= r[2];
    }
    vector<long long> usage(days);
    long long running = 0;
    for (int d = 0; d < days; ++d) usage[d] = running += diff[d];
    return usage;
}
