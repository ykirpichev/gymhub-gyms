// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto docs = gym::as<std::vector<std::vector<long long>>>(args[0]);
        auto b = gym::as<int>(args[1]);
        auto r = gym::as<int>(args[2]);
        auto min_agree = gym::as<int>(args[3]);
        return gym::timed([&] { return solve(docs, b, r, min_agree); });
    });
}
