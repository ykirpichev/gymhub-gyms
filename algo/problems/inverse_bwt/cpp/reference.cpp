#include <string>
#include <vector>
using namespace std;

// LF mapping: row -> first[c] + (number of c above row in the last column). Walk from row 0, then reverse.
string solve(string& last) {
    int n = last.size();
    vector<int> count(256, 0), rank(n);
    for (int i = 0; i < n; ++i) rank[i] = count[(unsigned char)last[i]]++;
    vector<int> first(256, 0);
    for (int c = 0, total = 0; c < 256; ++c) first[c] = total, total += count[c];
    string out(n - 1, ' ');
    int row = 0;
    for (int k = n - 2; k >= 0; --k) {
        unsigned char c = last[row];
        out[k] = c;
        row = first[c] + rank[row];
    }
    return out;
}
