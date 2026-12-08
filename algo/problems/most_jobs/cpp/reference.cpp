#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Earliest finish first: take every job that starts after the last taken job ends.
int solve(vector<vector<int>>& jobs) {
    vector<pair<int, int>> byEnd;  // (end, start)
    for (auto& j : jobs) byEnd.emplace_back(j[1], j[0]);
    sort(byEnd.begin(), byEnd.end());
    int count = 0;
    long long freeAt = LLONG_MIN;
    for (auto& [end, start] : byEnd) {
        if (start >= freeAt) {
            ++count;
            freeAt = end;
        }
    }
    return count;
}
