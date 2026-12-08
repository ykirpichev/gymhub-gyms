// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto n = gym::as<int>(args[0]);
        std::vector<Op> ops;
        for (const gym::Json& op : args[1].items) {
            auto name = gym::as<std::string>(op[0]);
            if (name == "add") ops.push_back({'a', gym::as<long long>(op[1]), gym::as<long long>(op[2])});
            else if (name == "sum") ops.push_back({'s', gym::as<long long>(op[1]), gym::as<long long>(op[2])});
            else if (name == "find") ops.push_back({'f', gym::as<long long>(op[1]), 0});
            else throw std::runtime_error("unknown op " + name);
        }
        return gym::timed([&] { return solve(n, ops); });
    });
}
