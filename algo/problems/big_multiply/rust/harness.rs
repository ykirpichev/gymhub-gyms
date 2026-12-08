// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let a: String = gym_io::arg(args, 0);
        let b: String = gym_io::arg(args, 1);
        gym_io::timed(move || solve(a, b))
    }));
}
