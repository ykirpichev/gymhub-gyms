#include <array>
#include <string>
#include <vector>
using namespace std;

// Aho-Corasick with a full goto table over 'a'..'z': missing transitions point where the failure
// link would lead, so the scan is one table lookup per character. Each node counts its visits;
// adding counts up the failure links (deepest first) gives every pattern's occurrences.
vector<long long> solve(string& text, vector<string>& patterns) {
    vector<array<int, 26>> go(1);
    go[0].fill(-1);
    vector<int> end;
    for (auto& p : patterns) {
        int node = 0;
        for (char ch : p) {
            int c = ch - 'a';
            if (go[node][c] == -1) {
                go[node][c] = go.size();
                go.emplace_back();
                go.back().fill(-1);
            }
            node = go[node][c];
        }
        end.push_back(node);
    }
    vector<int> fail(go.size(), 0), order;
    for (int c = 0; c < 26; ++c) {
        if (go[0][c] == -1) go[0][c] = 0;
        else order.push_back(go[0][c]);
    }
    for (size_t h = 0; h < order.size(); ++h) {
        int u = order[h];
        for (int c = 0; c < 26; ++c) {
            int v = go[u][c];
            if (v == -1) {
                go[u][c] = go[fail[u]][c];
            } else {
                fail[v] = go[fail[u]][c];
                order.push_back(v);
            }
        }
    }
    vector<long long> hits(go.size(), 0);
    int node = 0;
    for (char ch : text) ++hits[node = go[node][ch - 'a']];
    for (int i = order.size() - 1; i >= 0; --i) hits[fail[order[i]]] += hits[order[i]];
    vector<long long> out;
    for (int e : end) out.push_back(hits[e]);
    return out;
}
