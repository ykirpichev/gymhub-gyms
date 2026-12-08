#include <array>
#include <string>
#include <vector>
using namespace std;

// A suffix automaton of doc (every substring of doc is a path from the start state), then walk
// `output` through it: on a missing transition follow suffix links, which keep the longest
// suffix of the current match that still occurs in doc.
string solve(string& doc, string& output) {
    vector<array<int, 26>> next(1);
    next[0].fill(-1);
    vector<int> link{-1}, length{0};
    int last = 0;
    for (char ch : doc) {
        int c = ch - 'a', cur = next.size();
        next.emplace_back();
        next.back().fill(-1);
        link.push_back(0);
        length.push_back(length[last] + 1);
        int p = last;
        while (p != -1 && next[p][c] == -1) next[p][c] = cur, p = link[p];
        if (p != -1) {
            int q = next[p][c];
            if (length[q] == length[p] + 1) {
                link[cur] = q;
            } else {
                int clone = next.size();
                next.push_back(next[q]);
                link.push_back(link[q]);
                length.push_back(length[p] + 1);
                while (p != -1 && next[p][c] == q) next[p][c] = clone, p = link[p];
                link[q] = link[cur] = clone;
            }
        }
        last = cur;
    }
    int v = 0, l = 0, best = 0, best_end = -1;
    for (int i = 0; i < (int)output.size(); ++i) {
        int c = output[i] - 'a';
        while (v && next[v][c] == -1) v = link[v], l = length[v];
        if (next[v][c] != -1) v = next[v][c], ++l;
        else l = 0;
        if (l > best) best = l, best_end = i;
    }
    return best ? output.substr(best_end - best + 1, best) : "";
}
