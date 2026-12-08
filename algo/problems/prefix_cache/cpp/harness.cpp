// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto capacity = gym::as<int>(args[0]);
        struct Op {
            bool is_get;
            std::string key;
            int tokens;
        };
        std::vector<Op> ops;
        for (const gym::Json& op : args[1].items) {
            auto name = gym::as<std::string>(op[0]);
            if (name == "get") ops.push_back({true, gym::as<std::string>(op[1]), 0});
            else if (name == "put") ops.push_back({false, gym::as<std::string>(op[1]), gym::as<int>(op[2])});
            else throw std::runtime_error("unknown op " + name);
        }
        return gym::timed([&] {
            PrefixCache cache(capacity);
            // get returns an int, put a list of keys: each result is kept as JSON text.
            std::vector<gym::Raw> results;
            results.reserve(ops.size());
            for (const Op& op : ops) {
                if (op.is_get) results.push_back({gym::dump(cache.get(op.key))});
                else results.push_back({gym::dump(cache.put(op.key, op.tokens))});
            }
            return results;
        });
    });
}
