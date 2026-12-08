#include <algorithm>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Count each query inside (now - window, now] and remember its latest time; rank by
// (count desc, latest desc, query asc) and keep the first k with a partial sort.
vector<string> solve(vector<pair<int, string>>& log, int now, int window, int k) {
    unordered_map<string, pair<int, int>> stats;  // query -> (count, latest)
    for (auto& [t, query] : log) {
        if (now - window < t && t <= now) {
            auto& s = stats[query];
            if (s.first++ == 0 || t > s.second) s.second = t;
        }
    }
    vector<tuple<int, int, string>> ranked;
    ranked.reserve(stats.size());
    for (auto& [query, s] : stats) ranked.emplace_back(-s.first, -s.second, query);
    size_t keep = min<size_t>(k, ranked.size());
    partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end());
    vector<string> out;
    for (size_t i = 0; i < keep; ++i) out.push_back(get<2>(ranked[i]));
    return out;
}
