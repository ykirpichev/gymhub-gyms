#include <algorithm>
#include <vector>
using namespace std;

// Sort, then two pointers: if the smallest and largest fit, every model between them fits
// with the smallest too.
long long solve(vector<int>& sizes, int budget) {
    vector<long long> a(sizes.begin(), sizes.end());
    sort(a.begin(), a.end());
    long long pairs = 0;
    long long lo = 0, hi = (long long)a.size() - 1;
    while (lo < hi) {
        if (a[lo] + a[hi] <= budget) {
            pairs += hi - lo;
            ++lo;
        } else {
            --hi;
        }
    }
    return pairs;
}
