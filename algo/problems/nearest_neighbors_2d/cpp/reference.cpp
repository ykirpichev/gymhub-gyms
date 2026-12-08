#include <algorithm>
#include <vector>
using namespace std;

// 2-d tree stored implicitly: the median of ids[lo, hi) sits at mid, its halves on either side.
struct KdTree {
    vector<long long> x, y;
    vector<int> ids;
    void build(int lo, int hi, int axis) {
        if (hi - lo <= 1) return;
        int mid = (lo + hi) / 2;
        nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi, [&](int a, int b) {
            return axis == 0 ? x[a] < x[b] : y[a] < y[b];
        });
        build(lo, mid, axis ^ 1);
        build(mid + 1, hi, axis ^ 1);
    }
    void search(int lo, int hi, int axis, long long qx, long long qy, long long& best, int& best_id) const {
        if (lo >= hi) return;
        int mid = (lo + hi) / 2, i = ids[mid];
        long long d = (x[i] - qx) * (x[i] - qx) + (y[i] - qy) * (y[i] - qy);
        if (d < best || (d == best && i < best_id)) best = d, best_id = i;
        long long diff = axis == 0 ? qx - x[i] : qy - y[i];
        if (diff < 0) {
            search(lo, mid, axis ^ 1, qx, qy, best, best_id);
            if (diff * diff <= best) search(mid + 1, hi, axis ^ 1, qx, qy, best, best_id);
        } else {
            search(mid + 1, hi, axis ^ 1, qx, qy, best, best_id);
            if (diff * diff <= best) search(lo, mid, axis ^ 1, qx, qy, best, best_id);
        }
    }
};

vector<int> solve(vector<vector<int>>& points, vector<vector<int>>& queries) {
    KdTree tree;
    int n = points.size();
    for (int i = 0; i < n; ++i) tree.x.push_back(points[i][0]), tree.y.push_back(points[i][1]), tree.ids.push_back(i);
    tree.build(0, n, 0);
    vector<int> out;
    for (auto& q : queries) {
        long long best = -1ULL >> 1;
        int best_id = -1;
        tree.search(0, n, 0, q[0], q[1], best, best_id);
        out.push_back(best_id);
    }
    return out;
}
