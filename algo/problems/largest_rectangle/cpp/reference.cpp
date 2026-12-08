#include <vector>
using namespace std;

// A stack of indices with increasing heights. When a lower bar arrives, each taller bar popped
// is the shortest of a rectangle that spans from the new stack top to just before the new bar.
long long solve(vector<int>& heights) {
    vector<int> stack;
    long long best = 0;
    int n = heights.size();
    for (int i = 0; i <= n; ++i) {
        int h = i < n ? heights[i] : 0;
        while (!stack.empty() && heights[stack.back()] >= h) {
            long long top = heights[stack.back()];
            stack.pop_back();
            int left = stack.empty() ? -1 : stack.back();
            best = max(best, top * (i - left - 1));
        }
        stack.push_back(i);
    }
    return best;
}
