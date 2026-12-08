#include <algorithm>
#include <tuple>
#include <vector>
using namespace std;

// Events (time, kind, delta): at equal times frees (kind 0) come before allocations (kind 1).
// Apply every event of one time, then compare with the peak.
vector<long long> solve(vector<vector<int>>& allocs) {
    vector<tuple<long long, int, long long>> events;
    events.reserve(2 * allocs.size());
    for (auto& a : allocs) {
        events.emplace_back(a[1], 0, -a[2]);
        events.emplace_back(a[0], 1, a[2]);
    }
    sort(events.begin(), events.end());
    long long live = 0, peak = 0, peak_time = 0;
    size_t i = 0;
    while (i < events.size()) {
        long long t = get<0>(events[i]);
        while (i < events.size() && get<0>(events[i]) == t) live += get<2>(events[i++]);
        if (live > peak) {
            peak = live;
            peak_time = t;
        }
    }
    return {peak, peak_time};
}
