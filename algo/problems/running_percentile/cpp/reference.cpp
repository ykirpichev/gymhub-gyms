#include <functional>
#include <queue>
#include <vector>
using namespace std;

// low (max-heap) keeps exactly r = ceil(p * n / 100) smallest values; its top is the percentile.
vector<int> solve(vector<int>& stream, int p) {
    priority_queue<int> low;
    priority_queue<int, vector<int>, greater<int>> high;
    vector<int> out;
    out.reserve(stream.size());
    long long n = 0;
    for (int x : stream) {
        ++n;
        if (!low.empty() && x <= low.top()) low.push(x);
        else high.push(x);
        size_t r = (p * n + 99) / 100;
        while (low.size() > r) high.push(low.top()), low.pop();
        while (low.size() < r) low.push(high.top()), high.pop();
        out.push_back(low.top());
    }
    return out;
}
