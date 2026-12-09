// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto urls = gym::as<std::vector<long long>>(args[0]);
        auto m = gym::as<long long>(args[1]);
        auto k = gym::as<int>(args[2]);
        return gym::timed([&] { return solve(urls, m, k); });
    });
}
