// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto jobs = gym::as<int>(args[0]);
        auto gpus = gym::as<int>(args[1]);
        auto fits = gym::as<std::vector<std::vector<int>>>(args[2]);
        return gym::timed([&] { return solve(jobs, gpus, fits); });
    });
}
