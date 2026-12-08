#include <algorithm>
#include <vector>
using namespace std;

// Sort by start, keep one running span; when a kernel starts after it ends, close the span
// (add its length) and record the gap.
vector<long long> solve(vector<vector<int>>& kernels) {
    if (kernels.empty()) return {0, 0};
    vector<vector<int>> spans(kernels);
    sort(spans.begin(), spans.end());
    long long busy = 0, gap = 0;
    long long cur_start = spans[0][0], cur_end = spans[0][1];
    for (size_t i = 1; i < spans.size(); ++i) {
        long long start = spans[i][0], end = spans[i][1];
        if (start <= cur_end) {
            cur_end = max(cur_end, end);
        } else {
            busy += cur_end - cur_start;
            gap = max(gap, start - cur_end);
            cur_start = start;
            cur_end = end;
        }
    }
    busy += cur_end - cur_start;
    return {busy, gap};
}
