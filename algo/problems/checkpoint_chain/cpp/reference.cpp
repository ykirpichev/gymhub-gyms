#include <algorithm>
#include <limits>
#include <vector>
using namespace std;

// longest[i]: the longest strictly decreasing chain starting at i (patience sorting from the
// right). Then build the chain greedily from the left, taking the first index that still allows
// a chain of the needed length: that gives the lexicographically smallest indices.
vector<int> solve(vector<double>& losses) {
    int n = losses.size();
    vector<int> longest(n);
    vector<double> tails;
    for (int i = n - 1; i >= 0; --i) {
        auto it = lower_bound(tails.begin(), tails.end(), losses[i]);
        longest[i] = it - tails.begin() + 1;
        if (it == tails.end()) tails.push_back(losses[i]);
        else *it = losses[i];
    }
    vector<int> chain;
    int need = tails.size(), i = 0;
    double bound = numeric_limits<double>::infinity();
    while (need) {
        while (longest[i] < need || losses[i] >= bound) ++i;
        chain.push_back(i);
        bound = losses[i++];
        --need;
    }
    return chain;
}
