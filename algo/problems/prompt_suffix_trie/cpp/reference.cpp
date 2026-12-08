#include <array>
#include <string>
#include <vector>
using namespace std;

struct Answer {
    long long distinct;
    vector<long long> counts;
};

// Insert every suffix into a trie: each node is one distinct substring, and the number of
// suffixes passing through it is how often that substring occurs.
Answer solve(string& text, vector<string>& queries) {
    vector<array<int, 26>> child(1);
    child[0].fill(0);
    vector<long long> count(1, 0);
    int n = text.size();
    for (int i = 0; i < n; ++i) {
        int node = 0;
        for (int j = i; j < n; ++j) {
            int c = text[j] - 'a';
            if (!child[node][c]) {
                child[node][c] = child.size();
                child.emplace_back();
                child.back().fill(0);
                count.push_back(0);
            }
            node = child[node][c];
            ++count[node];
        }
    }
    Answer answer{(long long)child.size() - 1, {}};
    for (auto& q : queries) {
        int node = 0;
        for (char ch : q)
            if (node >= 0) node = child[node][ch - 'a'] ? child[node][ch - 'a'] : -1;
        answer.counts.push_back(node < 0 ? 0 : count[node]);
    }
    return answer;
}
