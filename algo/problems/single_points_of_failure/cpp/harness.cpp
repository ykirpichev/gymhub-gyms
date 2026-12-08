// Runs solution.cpp on the test cases. You do not need to edit this file.
#include "gym_io.hpp"
#include "solution.cpp"

int main() {
    return gym::serve([](const gym::Json& args) {
        auto n = gym::as<int>(args[0]);
        auto edges = gym::as<std::vector<std::vector<int>>>(args[1]);
        return gym::timed([&] {
            Result r = solve(n, edges);
            return gym::Raw{"{\"bridges\":" + gym::dump(r.bridges) + ",\"cut_vertices\":" + gym::dump(r.cut_vertices) + "}"};
        });
    });
}
