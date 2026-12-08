use std::collections::HashMap;

pub struct PrefixCache {
    capacity: i64,
}

impl PrefixCache {
    pub fn new(capacity: i64) -> Self {
        PrefixCache { capacity }
    }

    pub fn get(&mut self, key: &str) -> i64 {
        -1
    }

    pub fn put(&mut self, key: &str, tokens: i64) -> Vec<String> {
        vec![]
    }
}
