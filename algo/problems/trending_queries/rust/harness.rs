// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let log: Vec<(i64, String)> = gym_io::arg(args, 0);
        let now: i64 = gym_io::arg(args, 1);
        let window: i64 = gym_io::arg(args, 2);
        let k: usize = gym_io::arg(args, 3);
        gym_io::timed(move || solve(log, now, window, k))
    }));
}
