#include <random>
#include <utility>
#include <vector>
using namespace std;

struct Op {
    char kind;
    int a;
    long long b;
};

// An implicit treap: the key of a node is its position (the size of what is left of it), so
// split(t, k) cuts the sequence after k items. Reversal is a lazy flag swapped into children.
struct Treap {
    vector<int> l{0}, r{0}, size{0};
    vector<unsigned> prio{0};
    vector<long long> val{0}, sum{0};
    vector<char> flip{0};
    mt19937 rng{12345};

    int make(long long v) {
        l.push_back(0), r.push_back(0), size.push_back(1), prio.push_back(rng());
        val.push_back(v), sum.push_back(v), flip.push_back(0);
        return val.size() - 1;
    }
    void pull(int t) {
        size[t] = 1 + size[l[t]] + size[r[t]];
        sum[t] = val[t] + sum[l[t]] + sum[r[t]];
    }
    void push(int t) {
        if (t && flip[t]) {
            swap(l[t], r[t]);
            if (l[t]) flip[l[t]] ^= 1;
            if (r[t]) flip[r[t]] ^= 1;
            flip[t] = 0;
        }
    }
    pair<int, int> split(int t, int k) {  // first k items, the rest
        if (!t) return {0, 0};
        push(t);
        if (size[l[t]] >= k) {
            auto [a, b] = split(l[t], k);
            l[t] = b;
            pull(t);
            return {a, t};
        }
        auto [a, b] = split(r[t], k - size[l[t]] - 1);
        r[t] = a;
        pull(t);
        return {t, b};
    }
    int merge(int a, int b) {
        if (!a || !b) return a ? a : b;
        if (prio[a] > prio[b]) {
            push(a);
            r[a] = merge(r[a], b);
            pull(a);
            return a;
        }
        push(b);
        l[b] = merge(a, l[b]);
        pull(b);
        return b;
    }
};

vector<long long> solve(vector<int>& tokens, vector<Op>& ops) {
    Treap tr;
    int root = 0;
    for (int v : tokens) root = tr.merge(root, tr.make(v));
    vector<long long> out;
    for (const Op& op : ops) {
        if (op.kind == 'i') {
            auto [a, b] = tr.split(root, op.a);
            root = tr.merge(tr.merge(a, tr.make(op.b)), b);
        } else if (op.kind == 'e') {
            auto [a, rest] = tr.split(root, op.a);
            auto [mid, b] = tr.split(rest, 1);
            root = tr.merge(a, b);
        } else {
            auto [a, rest] = tr.split(root, op.a);
            auto [mid, b] = tr.split(rest, op.b - op.a + 1);
            if (op.kind == 'r') tr.flip[mid] ^= 1;
            else out.push_back(tr.sum[mid]);
            root = tr.merge(tr.merge(a, mid), b);
        }
    }
    return out;
}
