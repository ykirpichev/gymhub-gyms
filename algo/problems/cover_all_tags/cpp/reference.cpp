#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

// need[tag] counts how many more of each tag the window still needs (negative: spare copies).
// Grow on the right; while nothing is missing, record the window and shrink from the left.
int solve(vector<string>& events, vector<string>& required) {
    unordered_map<string, int> need;
    for (auto& tag : required) ++need[tag];
    int missing = required.size(), best = -1;
    size_t l = 0;
    for (size_t r = 0; r < events.size(); ++r) {
        if (need[events[r]]-- > 0) --missing;
        while (missing == 0) {
            int len = r - l + 1;
            if (best == -1 || len < best) best = len;
            if (++need[events[l++]] > 0) ++missing;
        }
    }
    return best;
}
