#include <vector>
using namespace std;

// Li Chao tree over integer x in [-10^6, 10^6], children created on demand.
struct Line { long long k, m; bool set; };

vector<long long> solve(vector<vector<long long>>& ops) {
    const long long LO = -1000000, HI = 1000000;
    vector<Line> line(1, {0, 0, false});
    vector<int> left(1, 0), right(1, 0);
    auto at = [](const Line& f, long long x) { return f.k * x + f.m; };
    auto child = [&](vector<int>& side, int node) {
        if (!side[node]) {
            line.push_back({0, 0, false}), left.push_back(0), right.push_back(0);
            side[node] = line.size() - 1;
        }
        return side[node];
    };
    vector<long long> out;
    for (auto& op : ops) {
        if (op[0] == 0) {
            Line f = {op[1], op[2], true};
            int node = 0;
            long long lo = LO, hi = HI;
            while (true) {
                if (!line[node].set) { line[node] = f; break; }
                long long mid = lo + (hi - lo) / 2;
                if (at(f, mid) < at(line[node], mid)) swap(line[node], f);
                if (lo == hi) break;
                if (at(f, lo) < at(line[node], lo)) node = child(left, node), hi = mid;
                else if (at(f, hi) < at(line[node], hi)) node = child(right, node), lo = mid + 1;
                else break;
            }
        } else {
            long long x = op[1], lo = LO, hi = HI, best = 0;
            bool any = false;
            int node = 0;
            while (true) {
                if (line[node].set) {
                    long long y = at(line[node], x);
                    if (!any || y < best) best = y, any = true;
                }
                long long mid = lo + (hi - lo) / 2;
                int next = x <= mid ? left[node] : right[node];
                if (x <= mid) hi = mid; else lo = mid + 1;
                if (!next) break;
                node = next;
            }
            out.push_back(best);
        }
    }
    return out;
}
