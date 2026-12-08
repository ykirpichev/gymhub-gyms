#include <vector>
using namespace std;

// prefix[i] = tokens[0] + ... + tokens[i-1]; a range sum is a difference of two prefixes.
vector<long long> solve(vector<int>& tokens, vector<vector<int>>& queries) {
    vector<long long> prefix(tokens.size() + 1, 0);
    for (size_t i = 0; i < tokens.size(); ++i) prefix[i + 1] = prefix[i] + tokens[i];
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) out.push_back(prefix[q[1] + 1] - prefix[q[0]]);
    return out;
}
