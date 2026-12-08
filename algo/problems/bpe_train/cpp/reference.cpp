#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

using Pair = pair<string, string>;

// Incremental BPE: pair counts weighted by word frequency, an index pair -> words containing it,
// and a heap of (count, pair) with lazy deletion. A merge only rescans the words it touches.
vector<Pair> solve(string& text, int num_merges) {
    map<string, long long> word_freq;
    {
        istringstream in(text);
        string word;
        while (in >> word) ++word_freq[word];
    }
    vector<vector<string>> words;
    vector<long long> freqs;
    for (auto& [word, freq] : word_freq) {
        // One symbol per character: a UTF-8 lead byte and its continuation bytes (10xxxxxx).
        vector<string> symbols;
        for (size_t i = 0; i < word.size();) {
            size_t j = i + 1;
            while (j < word.size() && (static_cast<unsigned char>(word[j]) & 0xC0) == 0x80) ++j;
            symbols.push_back(word.substr(i, j - i));
            i = j;
        }
        words.push_back(move(symbols));
        freqs.push_back(freq);
    }
    map<Pair, long long> counts;
    map<Pair, set<int>> where;
    for (int w = 0; w < (int)words.size(); ++w)
        for (size_t i = 0; i + 1 < words[w].size(); ++i) {
            Pair p{words[w][i], words[w][i + 1]};
            counts[p] += freqs[w];
            where[p].insert(w);
        }
    // Highest count first; ties go to the smallest pair: order by (-count, pair) ascending.
    priority_queue<pair<long long, Pair>, vector<pair<long long, Pair>>, greater<>> heap;
    for (auto& [p, c] : counts) heap.push({-c, p});
    vector<Pair> merges;
    while ((int)merges.size() < num_merges && !heap.empty()) {
        auto [neg, p] = heap.top();
        heap.pop();
        auto found = counts.find(p);
        if (found == counts.end() || found->second != -neg || neg == 0) continue;  // stale
        merges.push_back(p);
        string joined = p.first + p.second;
        map<Pair, long long> touched;
        vector<int> ids(where[p].begin(), where[p].end());
        for (int w : ids) {
            auto& symbols = words[w];
            long long freq = freqs[w];
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                Pair old{symbols[i], symbols[i + 1]};
                touched[old] = counts[old] -= freq;
                where[old].erase(w);
            }
            vector<string> out;
            for (size_t i = 0; i < symbols.size();) {
                if (i + 1 < symbols.size() && symbols[i] == p.first && symbols[i + 1] == p.second) {
                    out.push_back(joined);
                    i += 2;
                } else {
                    out.push_back(symbols[i++]);
                }
            }
            for (size_t i = 0; i + 1 < out.size(); ++i) {
                Pair now{out[i], out[i + 1]};
                touched[now] = counts[now] += freq;
                where[now].insert(w);
            }
            symbols = move(out);
        }
        for (auto& [q, c] : touched) {
            if (c > 0) heap.push({-c, q});
            else counts.erase(q);
        }
    }
    return merges;
}
