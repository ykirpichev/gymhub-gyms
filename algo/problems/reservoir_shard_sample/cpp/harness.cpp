// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto items = gym::as<std::vector<int>>(args[0]);
        auto k = gym::as<int>(args[1]);
        auto seed = gym::as<long long>(args[2]);
        return gym::timed([&] { return solve(items, k, seed); });
    });
}
