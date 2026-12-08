#include <random>
#include <utility>
#include <vector>
using namespace std;

// Quickselect with a random pivot and a Dutch-flag (three-way) partition, in place.
int solve(vector<int>& values, int k) {
    mt19937 rng(12345);
    int lo = 0, hi = values.size(), target = k - 1;   // search values[lo, hi)
    while (true) {
        int pivot = values[lo + rng() % (hi - lo)];
        int lt = lo, i = lo, gt = hi;                 // [lo,lt) < pivot, [lt,i) == pivot, [gt,hi) > pivot
        while (i < gt) {
            if (values[i] < pivot) swap(values[lt++], values[i++]);
            else if (values[i] > pivot) swap(values[i], values[--gt]);
            else ++i;
        }
        if (target < lt) hi = lt;
        else if (target < gt) return pivot;
        else lo = gt;
    }
}
