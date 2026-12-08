#include <vector>
using namespace std;

// One operation, built by the tests. Keep this struct as is.
struct Op {
    char kind;    // 'i' ["insert", pos, value], 'e' ["erase", pos], 'r' ["reverse", l, r], 's' ["sum", l, r]
    int a;        // pos or l
    long long b;  // value or r (unused for erase)
};

vector<long long> solve(vector<int>& tokens, vector<Op>& ops) {
    return {};
}
