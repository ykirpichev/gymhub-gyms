// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto grid = gym::as<std::vector<std::string>>(args[0]);
        auto start = gym::as<std::vector<int>>(args[1]);
        auto goal = gym::as<std::vector<int>>(args[2]);
        return gym::timed([&] { return solve(grid, start, goal); });
    });
}
