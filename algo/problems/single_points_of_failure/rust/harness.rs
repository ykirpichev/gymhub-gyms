// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use gym_io::{Json, ToJson};

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let n: usize = gym_io::arg(args, 0);
        let edges: Vec<(usize, usize)> = gym_io::arg(args, 1);
        gym_io::timed(move || {
            let answer = solve(n, edges);
            Json::object(vec![("bridges", answer.bridges.to_json()), ("cut_vertices", answer.cut_vertices.to_json())])
        })
    }));
}
