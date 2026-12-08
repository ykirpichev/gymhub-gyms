#include <string>
#include <vector>
using namespace std;

// Prefix function; the shortest period of s[:i+1] is i + 1 - pi[i].
vector<int> solve(string& s) {
    int n = s.size();
    vector<int> pi(n, 0), out(n);
    for (int i = 1, k = 0; i < n; ++i) {
        while (k && s[i] != s[k]) k = pi[k - 1];
        if (s[i] == s[k]) ++k;
        pi[i] = k;
    }
    for (int i = 0; i < n; ++i) out[i] = i + 1 - pi[i];
    return out;
}
