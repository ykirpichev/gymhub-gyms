#include <vector>
using namespace std;

// Sliding window: grow on the right; while the window reaches the target, record it and shrink.
int solve(vector<int>& tokens, long long target) {
    int best = 0;
    long long total = 0;
    size_t l = 0;
    for (size_t r = 0; r < tokens.size(); ++r) {
        total += tokens[r];
        while (total >= target) {
            int len = r - l + 1;
            if (best == 0 || len < best) best = len;
            total -= tokens[l++];
        }
    }
    return best;
}
