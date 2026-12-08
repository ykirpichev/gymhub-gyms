// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto text = gym::as<std::string>(args[0]);
        return gym::timed([&] {
            auto [sa, lcp] = solve(text);
            return gym::Raw{"{\"sa\":" + gym::dump(sa) + ",\"lcp\":" + gym::dump(lcp) + "}"};
        });
    });
}
