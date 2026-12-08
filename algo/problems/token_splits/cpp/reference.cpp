#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Memoized backtracking: splits[i] = every segmentation of text[i:], built once per position.
vector<string> solve(string& text, vector<string>& vocab) {
    vector<string> pieces(vocab);
    sort(pieces.begin(), pieces.end());
    pieces.erase(unique(pieces.begin(), pieces.end()), pieces.end());
    int n = text.size();
    vector<vector<string>> splits(n + 1);
    splits[n] = {""};
    for (int i = n - 1; i >= 0; --i)
        for (auto& p : pieces)
            if (text.compare(i, p.size(), p) == 0 && i + (int)p.size() <= n)
                for (auto& rest : splits[i + p.size()]) splits[i].push_back(rest.empty() ? p : p + " " + rest);
    vector<string> out = splits[0];
    sort(out.begin(), out.end());
    return out;
}
