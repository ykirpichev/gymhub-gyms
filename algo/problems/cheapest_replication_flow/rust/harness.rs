// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let n: usize = gym_io::arg(args, 0);
        let links: Vec<(usize, usize, i64, i64)> = gym_io::arg(args, 1);
        let source: usize = gym_io::arg(args, 2);
        let sink: usize = gym_io::arg(args, 3);
        let need: i64 = gym_io::arg(args, 4);
        gym_io::timed(move || solve(n, links, source, sink, need))
    }));
}
