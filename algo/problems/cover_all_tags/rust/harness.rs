// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let events: Vec<String> = gym_io::arg(args, 0);
        let required: Vec<String> = gym_io::arg(args, 1);
        gym_io::timed(move || solve(events, required))
    }));
}
