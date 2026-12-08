#include <algorithm>
#include <vector>
using namespace std;

// Patience sorting: tails[i] is the smallest tail of an increasing subsequence of length i + 1.
int solve(vector<int>& nums) {
    vector<int> tails;
    for (int x : nums) {
        auto it = lower_bound(tails.begin(), tails.end(), x);
        if (it == tails.end()) tails.push_back(x);
        else *it = x;
    }
    return tails.size();
}
