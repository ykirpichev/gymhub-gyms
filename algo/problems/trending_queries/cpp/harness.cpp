// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto log = gym::as<std::vector<std::pair<int, std::string>>>(args[0]);
        auto now = gym::as<int>(args[1]);
        auto window = gym::as<int>(args[2]);
        auto k = gym::as<int>(args[3]);
        return gym::timed([&] { return solve(log, now, window, k); });
    });
}
