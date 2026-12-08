#include <vector>
using namespace std;

struct Op {
    char kind;
    long long x;
    long long y;
};

// A Fenwick tree over shard counts. find(k) walks down from the highest power of two, skipping
// every block whose total is still below k.
vector<long long> solve(int n, vector<Op>& ops) {
    vector<long long> tree(n + 1, 0);
    long long total = 0;
    int top = 1;
    while (top * 2 <= n) top *= 2;
    vector<long long> out;
    for (const Op& op : ops) {
        if (op.kind == 'a') {
            total += op.y;
            for (int i = op.x + 1; i <= n; i += i & -i) tree[i] += op.y;
        } else if (op.kind == 's') {
            long long s = 0;
            for (int r = op.y + 1; r > 0; r -= r & -r) s += tree[r];
            for (int l = op.x; l > 0; l -= l & -l) s -= tree[l];
            out.push_back(s);
        } else {
            long long k = op.x;
            if (k > total) {
                out.push_back(-1);
                continue;
            }
            int pos = 0;
            for (int step = top; step; step >>= 1)
                if (pos + step <= n && tree[pos + step] < k) pos += step, k -= tree[pos];
            out.push_back(pos);
        }
    }
    return out;
}
