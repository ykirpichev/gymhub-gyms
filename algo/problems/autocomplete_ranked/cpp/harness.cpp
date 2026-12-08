// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto vocab = gym::as<std::vector<std::pair<std::string, int>>>(args[0]);
        auto prefixes = gym::as<std::vector<std::string>>(args[1]);
        auto k = gym::as<int>(args[2]);
        return gym::timed([&] { return solve(vocab, prefixes, k); });
    });
}
