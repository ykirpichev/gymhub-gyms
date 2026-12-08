// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let jobs: usize = gym_io::arg(args, 0);
        let gpus: usize = gym_io::arg(args, 1);
        let fits: Vec<(usize, usize)> = gym_io::arg(args, 2);
        gym_io::timed(move || solve(jobs, gpus, fits))
    }));
}
