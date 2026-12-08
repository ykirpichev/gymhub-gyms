#include <algorithm>
#include <vector>
using namespace std;

// best[i]: best total for the first i stages. Fill left to right, then walk back to recover the stages.
vector<int> solve(vector<long long>& values) {
    int n = values.size();
    vector<long long> best(n + 1, 0);
    if (n) best[1] = values[0];
    for (int i = 2; i <= n; ++i) best[i] = max(best[i - 1], best[i - 2] + values[i - 1]);
    vector<int> chosen;
    int i = n;
    while (i >= 1) {
        if (i >= 2 && best[i] == best[i - 1]) i -= 1;
        else if (i == 1 && best[1] == 0) i -= 1;
        else {
            chosen.push_back(i - 1);
            i -= 2;
        }
    }
    reverse(chosen.begin(), chosen.end());
    return chosen;
}
