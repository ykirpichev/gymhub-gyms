// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use gym_io::{Json, ToJson};

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let n: usize = gym_io::arg(args, 0);
        let links: Vec<(usize, usize, i64)> = gym_io::arg(args, 1);
        let src: usize = gym_io::arg(args, 2);
        let dst: usize = gym_io::arg(args, 3);
        gym_io::timed(move || {
            let cut = solve(n, links, src, dst);
            Json::object(vec![("cost", cut.cost.to_json()), ("links", cut.links.to_json())])
        })
    }));
}
