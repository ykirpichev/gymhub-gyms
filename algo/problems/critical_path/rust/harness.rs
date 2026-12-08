// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let ops: Vec<(String, i64, Vec<String>)> = gym_io::arg(args, 0);
        gym_io::timed(move || solve(ops))
    }));
}
