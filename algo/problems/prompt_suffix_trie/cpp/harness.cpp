// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto text = gym::as<std::string>(args[0]);
        auto queries = gym::as<std::vector<std::string>>(args[1]);
        return gym::timed([&] {
            Answer a = solve(text, queries);
            return gym::Raw{"{\"distinct\":" + gym::dump(a.distinct) + ",\"counts\":" + gym::dump(a.counts) + "}"};
        });
    });
}
