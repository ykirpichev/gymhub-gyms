// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto deltas = gym::as<std::vector<int>>(args[0]);
        auto k = gym::as<long long>(args[1]);
        return gym::timed([&] { return solve(deltas, k); });
    });
}
