#include <algorithm>
#include <vector>
using namespace std;

// Two sorted lists: starts and ends. Each start needs a room; every end at or before it frees one.
int solve(vector<vector<int>>& meetings) {
    vector<int> starts, ends;
    for (auto& m : meetings) {
        starts.push_back(m[0]);
        ends.push_back(m[1]);
    }
    sort(starts.begin(), starts.end());
    sort(ends.begin(), ends.end());
    int rooms = 0, best = 0;
    size_t j = 0;
    for (int s : starts) {
        while (ends[j] <= s) {  // a room freed at s can be reused at s
            ++j;
            --rooms;
        }
        best = max(best, ++rooms);
    }
    return best;
}
