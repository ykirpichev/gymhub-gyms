#include <algorithm>
#include <unordered_map>
#include <vector>
using namespace std;

vector<vector<int>> solve(vector<int>& tokens, int k) {
    unordered_map<int, int> counters;
    for (int t : tokens) {
        auto it = counters.find(t);
        if (it != counters.end()) {
            ++it->second;
        } else if ((int)counters.size() < k) {
            counters[t] = 1;
        } else {
            for (auto c = counters.begin(); c != counters.end();) {
                if (--c->second == 0) c = counters.erase(c);
                else ++c;
            }
        }
    }
    vector<vector<int>> out;
    for (auto& [t, c] : counters) out.push_back({t, c});
    sort(out.begin(), out.end());
    return out;
}
