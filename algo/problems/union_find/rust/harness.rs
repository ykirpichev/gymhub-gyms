// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let n: usize = gym_io::arg(args, 0);
        let ops: Vec<Op> = args
            .at(1)
            .items()
            .iter()
            .map(|op| {
                let (name, a, b): (String, usize, usize) = gym_io::from(op);
                match name.as_str() {
                    "union" => Op::Union(a, b),
                    "same" => Op::Same(a, b),
                    _ => panic!("unknown op {}", name),
                }
            })
            .collect();
        gym_io::timed(move || solve(n, ops))
    }));
}
