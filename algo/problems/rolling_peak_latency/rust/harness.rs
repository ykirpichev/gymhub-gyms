// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let times: Vec<i64> = gym_io::arg(args, 0);
        let latencies: Vec<i64> = gym_io::arg(args, 1);
        let window: i64 = gym_io::arg(args, 2);
        gym_io::timed(move || solve(times, latencies, window))
    }));
}
