// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto ops = gym::as<std::vector<std::vector<long long>>>(args[0]);
        auto d = gym::as<int>(args[1]);
        auto w = gym::as<int>(args[2]);
        auto conservative = gym::as<int>(args[3]);
        return gym::timed([&] { return solve(ops, d, w, conservative); });
    });
}
