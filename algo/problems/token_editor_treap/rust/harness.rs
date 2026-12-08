// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let tokens: Vec<i64> = gym_io::arg(args, 0);
        let ops: Vec<Op> = args
            .at(1)
            .items()
            .iter()
            .map(|op| match op.at(0).as_str() {
                "insert" => Op::Insert(gym_io::from(op.at(1)), gym_io::from(op.at(2))),
                "erase" => Op::Erase(gym_io::from(op.at(1))),
                "reverse" => Op::Reverse(gym_io::from(op.at(1)), gym_io::from(op.at(2))),
                "sum" => Op::Sum(gym_io::from(op.at(1)), gym_io::from(op.at(2))),
                other => panic!("unknown op {}", other),
            })
            .collect();
        gym_io::timed(move || solve(tokens, ops))
    }));
}
