// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let doc: String = gym_io::arg(args, 0);
        let output: String = gym_io::arg(args, 1);
        gym_io::timed(move || solve(doc, output))
    }));
}
