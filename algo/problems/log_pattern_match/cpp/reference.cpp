#include <string>
#include <vector>
using namespace std;

// Thompson NFA from a recursive-descent parse, simulated with a set of states per character.
struct Nfa {
    vector<char> chr;               // 0: no character edge
    vector<int> next;
    vector<vector<int>> eps;
    string p;
    size_t pos = 0;

    int state() {
        chr.push_back(0), next.push_back(-1), eps.push_back({});
        return chr.size() - 1;
    }
    pair<int, int> alternation() {
        auto [start, end] = concat();
        while (pos < p.size() && p[pos] == '|') {
            ++pos;
            auto [s2, e2] = concat();
            int s = state(), e = state();
            eps[s] = {start, s2};
            eps[end].push_back(e), eps[e2].push_back(e);
            start = s, end = e;
        }
        return {start, end};
    }
    pair<int, int> concat() {
        int start = state(), end = start;
        while (pos < p.size() && p[pos] != '|' && p[pos] != ')') {
            auto [s, e] = repeat();
            eps[end].push_back(s);
            end = e;
        }
        return {start, end};
    }
    pair<int, int> repeat() {
        auto [start, end] = atom();
        while (pos < p.size() && p[pos] == '*') {
            ++pos;
            int s = state(), e = state();
            eps[s] = {start, e};
            eps[end].push_back(start), eps[end].push_back(e);
            start = s, end = e;
        }
        return {start, end};
    }
    pair<int, int> atom() {
        char c = p[pos++];
        if (c == '(') {
            auto fragment = alternation();
            ++pos;
            return fragment;
        }
        int s = state(), e = state();
        chr[s] = c, next[s] = e;
        return {s, e};
    }
    // add s and everything reachable by empty edges to `set`
    void add(int s, vector<int>& set, vector<int>& mark, int stamp) const {
        vector<int> stack = {s};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            if (mark[u] == stamp) continue;
            mark[u] = stamp;
            set.push_back(u);
            for (int v : eps[u]) stack.push_back(v);
        }
    }
};

vector<bool> solve(string& pattern, vector<string>& lines) {
    Nfa nfa;
    nfa.p = pattern;
    auto [start, accept] = nfa.alternation();
    vector<int> mark(nfa.chr.size(), -1);
    int stamp = 0;
    vector<bool> out;
    for (auto& line : lines) {
        vector<int> current, following;
        nfa.add(start, current, mark, ++stamp);
        for (char c : line) {
            following.clear();
            ++stamp;
            for (int s : current)
                if (nfa.chr[s] && (nfa.chr[s] == c || nfa.chr[s] == '.')) nfa.add(nfa.next[s], following, mark, stamp);
            swap(current, following);
            if (current.empty()) break;
        }
        bool ok = false;
        for (int s : current) ok |= s == accept;
        out.push_back(ok);
    }
    return out;
}
