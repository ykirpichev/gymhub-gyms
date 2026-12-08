#include <vector>
using namespace std;

// 0/1 knapsack over capacities, iterating capacity downward so each item is used at most once.
long long solve(vector<int>& weights, vector<int>& values, int capacity) {
    vector<long long> best(capacity + 1, 0);
    for (size_t i = 0; i < weights.size(); ++i) {
        int w = weights[i];
        for (int c = capacity; c >= w; --c) best[c] = max(best[c], best[c - w] + values[i]);
    }
    return best[capacity];
}
