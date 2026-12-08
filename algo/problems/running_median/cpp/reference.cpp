#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Two heaps: low (a max-heap) holds the smaller half, high (a min-heap) the larger half,
// with low never smaller than high and never more than one bigger.
vector<double> solve(vector<int>& nums) {
    priority_queue<long long> low;
    priority_queue<long long, vector<long long>, greater<long long>> high;
    vector<double> out;
    out.reserve(nums.size());
    for (int x : nums) {
        low.push(x);
        high.push(low.top());
        low.pop();
        if (high.size() > low.size()) {
            low.push(high.top());
            high.pop();
        }
        out.push_back(low.size() > high.size() ? double(low.top()) : (low.top() + high.top()) / 2.0);
    }
    return out;
}
