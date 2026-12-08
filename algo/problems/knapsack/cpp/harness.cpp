// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto weights = gym::as<std::vector<int>>(args[0]);
        auto values = gym::as<std::vector<int>>(args[1]);
        auto capacity = gym::as<int>(args[2]);
        return gym::timed([&] { return solve(weights, values, capacity); });
    });
}
