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
                let (l, r): (usize, usize) = (gym_io::from(op.at(1)), gym_io::from(op.at(2)));
                match op.at(0).as_str() {
                    "add" => Op::Add(l, r, gym_io::from(op.at(3))),
                    "max" => Op::Max(l, r),
                    "sum" => Op::Sum(l, r),
                    other => panic!("unknown op {}", other),
                }
            })
            .collect();
        gym_io::timed(move || solve(n, ops))
    }));
}
