#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Insert words best-first into a trie; every node keeps the first k words that pass through it,
// so a query is a walk down the prefix.
vector<vector<string>> solve(vector<pair<string, int>>& vocab, vector<string>& prefixes, int k) {
    unordered_map<string, long long> totals;
    for (auto& [word, count] : vocab) totals[word] += count;
    vector<pair<long long, string>> ranked;
    for (auto& [word, total] : totals) ranked.emplace_back(-total, word);
    sort(ranked.begin(), ranked.end());

    struct Node {
        unordered_map<char, int> child;
        vector<int> top;  // indices into ranked
    };
    vector<Node> trie(1);
    for (int w = 0; w < (int)ranked.size(); ++w) {
        int node = 0;
        if ((int)trie[0].top.size() < k) trie[0].top.push_back(w);
        for (char ch : ranked[w].second) {
            auto it = trie[node].child.find(ch);
            int next;
            if (it == trie[node].child.end()) {
                next = trie.size();
                trie[node].child[ch] = next;
                trie.emplace_back();
            } else {
                next = it->second;
            }
            node = next;
            if ((int)trie[node].top.size() < k) trie[node].top.push_back(w);
        }
    }
    vector<vector<string>> out;
    for (auto& prefix : prefixes) {
        int node = 0;
        for (char ch : prefix) {
            auto it = trie[node].child.find(ch);
            if (it == trie[node].child.end()) {
                node = -1;
                break;
            }
            node = it->second;
        }
        vector<string> words;
        if (node >= 0)
            for (int w : trie[node].top) words.push_back(ranked[w].second);
        out.push_back(move(words));
    }
    return out;
}
