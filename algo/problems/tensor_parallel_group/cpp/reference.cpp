#include <tuple>
#include <vector>
using namespace std;

// For each GPU i, the widest run where it is the minimum: nearest smaller on each side with a
// monotonic stack. Candidate size = free[i] * k; ties prefer smaller k, then smaller start.
vector<long long> solve(vector<int>& free) {
    int n = free.size();
    vector<int> left(n), stack;
    for (int i = 0; i < n; ++i) {
        while (!stack.empty() && free[stack.back()] >= free[i]) stack.pop_back();
        left[i] = stack.empty() ? 0 : stack.back() + 1;
        stack.push_back(i);
    }
    stack.clear();
    tuple<long long, long long, long long> best{1, 0, 0};  // (-size, k, start)
    bool have = false;
    for (int i = n - 1; i >= 0; --i) {
        while (!stack.empty() && free[stack.back()] >= free[i]) stack.pop_back();
        int right = stack.empty() ? n - 1 : stack.back() - 1;
        stack.push_back(i);
        long long k = right - left[i] + 1;
        tuple<long long, long long, long long> cand{-(long long)free[i] * k, k, left[i]};
        if (!have || cand < best) best = cand, have = true;
    }
    long long size = -get<0>(best);
    if (size == 0) return {0, 0, 1};
    return {size, get<2>(best), get<1>(best)};
}
