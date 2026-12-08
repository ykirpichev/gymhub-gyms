// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use gym_io::{Json, ToJson};

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let capacity: i64 = gym_io::arg(args, 0);
        let ops: Vec<(bool, String, i64)> = args
            .at(1)
            .items()
            .iter()
            .map(|op| match op.at(0).as_str() {
                "get" => (true, op.at(1).as_str().to_string(), 0),
                "put" => (false, op.at(1).as_str().to_string(), gym_io::from::<i64>(op.at(2))),
                other => panic!("unknown op {}", other),
            })
            .collect();
        gym_io::timed(move || {
            let mut cache = PrefixCache::new(capacity);
            // get returns a number, put a list of keys: each result is kept as a JSON value.
            let mut results: Vec<Json> = Vec::with_capacity(ops.len());
            for (is_get, key, tokens) in &ops {
                if *is_get {
                    results.push(Json::Int(cache.get(key)));
                } else {
                    results.push(cache.put(key, *tokens).to_json());
                }
            }
            results
        })
    }));
}
