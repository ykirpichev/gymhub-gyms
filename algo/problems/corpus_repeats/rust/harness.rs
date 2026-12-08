// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use gym_io::{Json, ToJson};

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let text: String = gym_io::arg(args, 0);
        gym_io::timed(move || {
            let (distinct, repeat) = solve(text);
            Json::object(vec![("distinct", distinct.to_json()), ("longest_repeat", repeat.to_json())])
        })
    }));
}
