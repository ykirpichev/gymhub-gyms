#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Z-function of prompt + '#' + log; the entries after the separator are the answers.
vector<int> solve(string& prompt, string& log) {
    string w = prompt + "#" + log;
    int n = w.size();
    vector<int> z(n, 0);
    for (int i = 1, l = 0, r = 0; i < n; ++i) {
        if (i < r) z[i] = min(r - i, z[i - l]);
        while (i + z[i] < n && w[z[i]] == w[i + z[i]]) ++z[i];
        if (i + z[i] > r) l = i, r = i + z[i];
    }
    return vector<int>(z.begin() + prompt.size() + 1, z.end());
}
