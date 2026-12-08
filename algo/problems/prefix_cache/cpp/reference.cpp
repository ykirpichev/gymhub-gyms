#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// A list of (key, tokens), most recent first, plus a hash map from key to its list node.
// put evicts from the back until the new entry fits the token budget.
class PrefixCache {
  public:
    PrefixCache(int capacity) : capacity(capacity) {}

    int get(const string& key) {
        auto it = where.find(key);
        if (it == where.end()) return -1;
        order.splice(order.begin(), order, it->second);
        return it->second->second;
    }

    vector<string> put(const string& key, int tokens) {
        auto it = where.find(key);
        if (it != where.end()) {
            used -= it->second->second;
            order.erase(it->second);
            where.erase(it);
        }
        vector<string> evicted;
        if (tokens > capacity) return evicted;
        while (used + tokens > capacity) {
            auto& [old, size] = order.back();
            used -= size;
            evicted.push_back(old);
            where.erase(old);
            order.pop_back();
        }
        order.emplace_front(key, tokens);
        where[key] = order.begin();
        used += tokens;
        return evicted;
    }

  private:
    long long capacity, used = 0;
    list<pair<string, int>> order;
    unordered_map<string, list<pair<string, int>>::iterator> where;
};
