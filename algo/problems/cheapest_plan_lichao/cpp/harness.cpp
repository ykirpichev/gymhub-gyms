// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto ops = gym::as<std::vector<std::vector<long long>>>(args[0]);
        return gym::timed([&] { return solve(ops); });
    });
}
