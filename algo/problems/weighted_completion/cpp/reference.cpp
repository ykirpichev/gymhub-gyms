#include <algorithm>
#include <vector>
using namespace std;

// Ratio rule: run jobs by weight/minutes, largest first. Compare w_a*l_b with w_b*l_a, no division.
long long solve(vector<vector<int>>& jobs) {
    sort(jobs.begin(), jobs.end(), [](const vector<int>& a, const vector<int>& b) {
        return (long long)a[0] * b[1] > (long long)b[0] * a[1];
    });
    long long total = 0, clock = 0;
    for (auto& job : jobs) {
        clock += job[1];
        total += job[0] * clock;
    }
    return total;
}
