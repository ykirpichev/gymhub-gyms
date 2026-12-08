#include <vector>
using namespace std;

// What you return. Keep this struct as is: the tests read it.
struct Cut {
    long long cost;
    vector<int> links;  // indices into `links`, sorted
};

Cut solve(int n, vector<vector<int>>& links, int src, int dst) {
    return {0, {}};
}
