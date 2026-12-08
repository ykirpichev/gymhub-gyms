// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto text = gym::as<std::string>(args[0]);
        return gym::timed([&] {
            auto [distinct, repeat] = solve(text);
            return gym::Raw{"{\"distinct\":" + gym::dump(distinct) + ",\"longest_repeat\":" + gym::dump(repeat) + "}"};
        });
    });
}
