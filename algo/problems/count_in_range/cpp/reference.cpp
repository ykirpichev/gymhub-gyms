#include <algorithm>
#include <vector>
using namespace std;

// Two binary searches per query: the first index >= lo and the first index > hi.
vector<int> solve(vector<int>& timestamps, vector<vector<int>>& queries) {
    vector<int> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        auto first = lower_bound(timestamps.begin(), timestamps.end(), q[0]);
        auto last = upper_bound(timestamps.begin(), timestamps.end(), q[1]);
        out.push_back(max(0, int(last - first)));
    }
    return out;
}
