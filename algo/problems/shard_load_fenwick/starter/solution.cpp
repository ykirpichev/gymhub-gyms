#include <vector>
using namespace std;

// One operation, built by the tests. Keep this struct as is.
struct Op {
    char kind;    // 'a' for ["add", i, d], 's' for ["sum", l, r], 'f' for ["find", k]
    long long x;  // i, l or k
    long long y;  // d or r (unused for find)
};

vector<long long> solve(int n, vector<Op>& ops) {
    return {};
}
