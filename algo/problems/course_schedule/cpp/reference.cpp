#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Kahn's algorithm with a min-heap of ready courses, so ties go to the smallest number.
vector<int> solve(int n, vector<vector<int>>& prerequisites) {
    vector<vector<int>> after(n);
    vector<int> waiting(n, 0);
    for (auto& p : prerequisites) {
        after[p[1]].push_back(p[0]);
        ++waiting[p[0]];
    }
    priority_queue<int, vector<int>, greater<int>> ready;
    for (int c = 0; c < n; ++c)
        if (waiting[c] == 0) ready.push(c);
    vector<int> order;
    while (!ready.empty()) {
        int c = ready.top();
        ready.pop();
        order.push_back(c);
        for (int d : after[c])
            if (--waiting[d] == 0) ready.push(d);
    }
    if ((int)order.size() != n) order.clear();
    return order;
}
