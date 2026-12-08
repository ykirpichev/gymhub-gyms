#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Divide and conquer: sort by x, recurse on halves, merge by y, check the strip around the split.
typedef pair<long long, long long> P;   // (x, y)

static long long sq(long long v) { return v * v; }

static long long rec(vector<P>& pts, vector<P>& buf, int lo, int hi) {
    if (hi - lo <= 3) {
        long long best = LLONG_MAX;
        for (int i = lo; i < hi; ++i)
            for (int j = i + 1; j < hi; ++j) best = min(best, sq(pts[i].first - pts[j].first) + sq(pts[i].second - pts[j].second));
        sort(pts.begin() + lo, pts.begin() + hi, [](const P& a, const P& b) { return a.second < b.second; });
        return best;
    }
    int mid = (lo + hi) / 2;
    long long mid_x = pts[mid].first;
    long long best = min(rec(pts, buf, lo, mid), rec(pts, buf, mid, hi));
    merge(pts.begin() + lo, pts.begin() + mid, pts.begin() + mid, pts.begin() + hi, buf.begin(),
          [](const P& a, const P& b) { return a.second < b.second; });
    copy(buf.begin(), buf.begin() + (hi - lo), pts.begin() + lo);
    int m = 0;
    for (int i = lo; i < hi; ++i)
        if (sq(pts[i].first - mid_x) < best) buf[m++] = pts[i];
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m && sq(buf[j].second - buf[i].second) < best; ++j)
            best = min(best, sq(buf[j].first - buf[i].first) + sq(buf[j].second - buf[i].second));
    return best;
}

long long solve(vector<vector<int>>& points) {
    vector<P> pts;
    for (auto& p : points) pts.push_back({p[0], p[1]});
    sort(pts.begin(), pts.end());
    vector<P> buf(pts.size());
    return rec(pts, buf, 0, pts.size());
}
