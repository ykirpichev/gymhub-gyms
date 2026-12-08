#include <deque>
#include <vector>
using namespace std;

// A deque of indices with strictly decreasing latencies: the front is the window's maximum.
// Drop the front once its time falls out of (t - window, t].
vector<int> solve(vector<int>& times, vector<int>& latencies, int window) {
    deque<int> dq;
    vector<int> out;
    out.reserve(times.size());
    for (int i = 0; i < (int)times.size(); ++i) {
        while (!dq.empty() && latencies[dq.back()] <= latencies[i]) dq.pop_back();
        dq.push_back(i);
        while ((long long)times[dq.front()] <= (long long)times[i] - window) dq.pop_front();
        out.push_back(latencies[dq.front()]);
    }
    return out;
}
