#include <algorithm>
#include <vector>
using namespace std;

struct Op {
    char kind;
    int l, r;
    long long x;
};

// A segment tree that keeps max and sum per node, with a lazy "add x to the whole range" tag that
// is pushed to the children only when a query or update goes below the node.
struct Tree {
    int n;
    vector<long long> mx, sm, lz;
    Tree(int n) : n(n), mx(4 * n, 0), sm(4 * n, 0), lz(4 * n, 0) {}
    void apply(int i, int lo, int hi, long long x) {
        mx[i] += x;
        sm[i] += x * (hi - lo + 1);
        lz[i] += x;
    }
    void push(int i, int lo, int mid, int hi) {
        if (lz[i]) {
            apply(2 * i, lo, mid, lz[i]);
            apply(2 * i + 1, mid + 1, hi, lz[i]);
            lz[i] = 0;
        }
    }
    void update(int i, int lo, int hi, int l, int r, long long x) {
        if (l <= lo && hi <= r) return apply(i, lo, hi, x);
        int mid = (lo + hi) / 2;
        push(i, lo, mid, hi);
        if (l <= mid) update(2 * i, lo, mid, l, r, x);
        if (r > mid) update(2 * i + 1, mid + 1, hi, l, r, x);
        mx[i] = max(mx[2 * i], mx[2 * i + 1]);
        sm[i] = sm[2 * i] + sm[2 * i + 1];
    }
    pair<long long, long long> query(int i, int lo, int hi, int l, int r) {
        if (l <= lo && hi <= r) return {mx[i], sm[i]};
        int mid = (lo + hi) / 2;
        push(i, lo, mid, hi);
        if (r <= mid) return query(2 * i, lo, mid, l, r);
        if (l > mid) return query(2 * i + 1, mid + 1, hi, l, r);
        auto [m1, s1] = query(2 * i, lo, mid, l, r);
        auto [m2, s2] = query(2 * i + 1, mid + 1, hi, l, r);
        return {max(m1, m2), s1 + s2};
    }
};

vector<long long> solve(int n, vector<Op>& ops) {
    Tree tree(n);
    vector<long long> out;
    for (const Op& op : ops) {
        if (op.kind == 'a') {
            tree.update(1, 0, n - 1, op.l, op.r, op.x);
        } else {
            auto [m, s] = tree.query(1, 0, n - 1, op.l, op.r);
            out.push_back(op.kind == 'm' ? m : s);
        }
    }
    return out;
}
