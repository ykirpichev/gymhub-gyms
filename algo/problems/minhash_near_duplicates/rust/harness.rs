// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let docs: Vec<Vec<u64>> = gym_io::arg(args, 0);
        let b: usize = gym_io::arg(args, 1);
        let r: usize = gym_io::arg(args, 2);
        let min_agree: usize = gym_io::arg(args, 3);
        gym_io::timed(move || solve(docs, b, r, min_agree))
    }));
}
