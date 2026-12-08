#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Sort the distinct words once; the words with a prefix are a contiguous run starting at
// lower_bound(prefix). Take up to three of them.
vector<vector<string>> solve(vector<string>& words, vector<string>& prefixes) {
    vector<string> vocab(words);
    sort(vocab.begin(), vocab.end());
    vocab.erase(unique(vocab.begin(), vocab.end()), vocab.end());
    vector<vector<string>> out;
    out.reserve(prefixes.size());
    for (auto& prefix : prefixes) {
        vector<string> found;
        for (auto it = lower_bound(vocab.begin(), vocab.end(), prefix);
             it != vocab.end() && found.size() < 3 && it->compare(0, prefix.size(), prefix) == 0; ++it)
            found.push_back(*it);
        out.push_back(move(found));
    }
    return out;
}
