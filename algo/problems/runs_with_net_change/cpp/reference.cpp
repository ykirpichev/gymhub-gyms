#include <unordered_map>
#include <vector>
using namespace std;

// A run (l, r) sums to k when prefix[r+1] - prefix[l] == k: count earlier prefixes equal to prefix - k.
long long solve(vector<int>& deltas, long long k) {
    unordered_map<long long, long long> seen;
    seen.reserve(2 * deltas.size() + 1);
    seen[0] = 1;
    long long prefix = 0, runs = 0;
    for (int d : deltas) {
        prefix += d;
        auto it = seen.find(prefix - k);
        if (it != seen.end()) runs += it->second;
        ++seen[prefix];
    }
    return runs;
}
