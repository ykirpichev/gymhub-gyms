// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let ops: Vec<Vec<u64>> = gym_io::arg(args, 0);
        let d: usize = gym_io::arg(args, 1);
        let w: usize = gym_io::arg(args, 2);
        let conservative: i64 = gym_io::arg(args, 3);
        gym_io::timed(move || solve(ops, d, w, conservative))
    }));
}
