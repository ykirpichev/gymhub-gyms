#include <vector>
using namespace std;

// One operation, built by the tests. Keep this struct as is.
struct Op {
    char kind;    // 'a' for ["add", l, r, x], 'm' for ["max", l, r], 's' for ["sum", l, r]
    int l, r;
    long long x;  // only for add
};

vector<long long> solve(int n, vector<Op>& ops) {
    return {};
}
