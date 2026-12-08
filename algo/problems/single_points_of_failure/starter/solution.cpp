#include <utility>
#include <vector>
using namespace std;

// What you return. Keep this struct as is: the tests read it.
struct Result {
    vector<pair<int, int>> bridges;  // sorted, each with u < v
    vector<int> cut_vertices;        // sorted
};

Result solve(int n, vector<vector<int>>& edges) {
    return {};
}
