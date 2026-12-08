#include <list>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

class PrefixCache {
  public:
    PrefixCache(int capacity) {}

    int get(const string& key) {
        return -1;
    }

    vector<string> put(const string& key, int tokens) {
        return {};
    }
};
