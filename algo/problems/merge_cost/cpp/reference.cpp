#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Huffman's greedy: always merge the two smallest files.
long long solve(vector<int>& sizes) {
    priority_queue<long long, vector<long long>, greater<long long>> heap(sizes.begin(), sizes.end());
    long long cost = 0;
    while (heap.size() > 1) {
        long long a = heap.top(); heap.pop();
        long long b = heap.top(); heap.pop();
        cost += a + b;
        heap.push(a + b);
    }
    return cost;
}
