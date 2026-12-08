// Runs solution.rs on the test cases. You do not need to edit this file.
mod gym_io;
include!("solution.rs");

use std::collections::HashMap as KeyIds;

fn main() {
    std::process::exit(gym_io::serve(|args| {
        let capacity: usize = gym_io::arg(args, 0);
        // Keys arrive as ints, or as strings in a few tests. Strings get stable int ids
        // that do not collide with the int keys used by the tests.
        let mut ids: KeyIds<String, i64> = KeyIds::new();
        let ops: Vec<(bool, i64, i64)> = args
            .at(1)
            .items()
            .iter()
            .map(|op| {
                let key = if op.at(1).is_str() {
                    let next = 1_000_000_000 + ids.len() as i64;
                    *ids.entry(op.at(1).as_str().to_string()).or_insert(next)
                } else {
                    gym_io::from::<i64>(op.at(1))
                };
                match op.at(0).as_str() {
                    "get" => (true, key, 0),
                    "put" => (false, key, gym_io::from::<i64>(op.at(2))),
                    other => panic!("unknown op {}", other),
                }
            })
            .collect();
        gym_io::timed(move || {
            let mut cache = LruCache::new(capacity);
            let mut results = Vec::new();
            for &(is_get, key, value) in &ops {
                if is_get {
                    results.push(cache.get(key));
                } else {
                    cache.put(key, value);
                }
            }
            results
        })
    }));
}
