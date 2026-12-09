// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let urls: Vec<u64> = gym_io::arg(args, 0);
        let m: u64 = gym_io::arg(args, 1);
        let k: usize = gym_io::arg(args, 2);
        gym_io::timed(move || solve(urls, m, k))
    }));
}
