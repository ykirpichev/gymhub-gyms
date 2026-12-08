// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use gym_io::{Json, ToJson};

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let text: String = gym_io::arg(args, 0);
        let queries: Vec<String> = gym_io::arg(args, 1);
        gym_io::timed(move || {
            let answer = solve(text, queries);
            Json::object(vec![("distinct", answer.distinct.to_json()), ("counts", answer.counts.to_json())])
        })
    }));
}
