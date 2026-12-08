#include <algorithm>
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// By deadline; keep a min-heap of the chosen values and drop the smallest whenever more jobs
// are chosen than the current deadline allows.
long long solve(vector<vector<int>>& jobs) {
    vector<pair<int, int>> sorted;
    for (auto& j : jobs) sorted.emplace_back(j[0], j[1]);
    sort(sorted.begin(), sorted.end());
    priority_queue<long long, vector<long long>, greater<long long>> heap;
    for (auto& [deadline, value] : sorted) {
        heap.push(value);
        if ((long long)heap.size() > deadline) heap.pop();
    }
    long long total = 0;
    while (!heap.empty()) total += heap.top(), heap.pop();
    return total;
}
