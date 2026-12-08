// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let weights: Vec<usize> = gym_io::arg(args, 0);
        let values: Vec<i64> = gym_io::arg(args, 1);
        let capacity: usize = gym_io::arg(args, 2);
        gym_io::timed(move || solve(weights, values, capacity))
    }));
}
