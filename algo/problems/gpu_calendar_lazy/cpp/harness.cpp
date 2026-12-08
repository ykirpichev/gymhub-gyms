// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto n = gym::as<int>(args[0]);
        std::vector<Op> ops;
        for (const gym::Json& op : args[1].items) {
            auto name = gym::as<std::string>(op[0]);
            if (name != "add" && name != "max" && name != "sum") throw std::runtime_error("unknown op " + name);
            ops.push_back({name[0], gym::as<int>(op[1]), gym::as<int>(op[2]), name == "add" ? gym::as<long long>(op[3]) : 0});
        }
        return gym::timed([&] { return solve(n, ops); });
    });
}
