#include <unordered_map>
#include <vector>
using namespace std;

// Sliding window with a count per expert; shrink from the left while more than k are inside.
int solve(vector<int>& experts, int k) {
    unordered_map<int, int> count;
    int best = 0;
    size_t l = 0;
    for (size_t r = 0; r < experts.size(); ++r) {
        ++count[experts[r]];
        while ((int)count.size() > k) {
            auto it = count.find(experts[l++]);
            if (--it->second == 0) count.erase(it);
        }
        best = max(best, int(r - l + 1));
    }
    return best;
}
