#include <string>
#include <vector>
using namespace std;

// What you return. Keep this struct as is: the tests read it.
struct Answer {
    long long distinct;        // distinct non-empty substrings
    vector<long long> counts;  // occurrences of each query
};

Answer solve(string& text, vector<string>& queries) {
    return {0, {}};
}
