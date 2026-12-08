// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let text: String = gym_io::arg(args, 0);
        let num_merges: usize = gym_io::arg(args, 1);
        gym_io::timed(move || solve(text, num_merges))
    }));
}
