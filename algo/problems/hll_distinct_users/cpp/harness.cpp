// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto items = gym::as<std::vector<long long>>(args[0]);
        auto p = gym::as<int>(args[1]);
        auto checkpoints = gym::as<std::vector<int>>(args[2]);
        return gym::timed([&] { return solve(items, p, checkpoints); });
    });
}
