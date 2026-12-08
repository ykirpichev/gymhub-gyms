// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto n = gym::as<int>(args[0]);
        auto links = gym::as<std::vector<std::vector<int>>>(args[1]);
        auto src = gym::as<int>(args[2]);
        auto dst = gym::as<int>(args[3]);
        return gym::timed([&] {
            Cut c = solve(n, links, src, dst);
            return gym::Raw{"{\"cost\":" + gym::dump(c.cost) + ",\"links\":" + gym::dump(c.links) + "}"};
        });
    });
}
