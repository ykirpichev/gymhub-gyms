#include <algorithm>
#include <numeric>
#include <vector>
using namespace std;

// Days needed is monotone in the capacity: binary search the smallest capacity that needs <= days.
static int days_needed(const vector<int>& weights, long long capacity) {
    int days = 1;
    long long load = 0;
    for (int w : weights) {
        if (load + w > capacity) {
            ++days;
            load = 0;
        }
        load += w;
    }
    return days;
}

long long solve(vector<int>& weights, int days) {
    long long lo = *max_element(weights.begin(), weights.end());
    long long hi = accumulate(weights.begin(), weights.end(), 0LL);
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (days_needed(weights, mid) <= days) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
