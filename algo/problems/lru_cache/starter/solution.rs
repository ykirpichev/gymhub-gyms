use std::collections::HashMap;

pub struct LruCache {
    capacity: usize,
}

impl LruCache {
    pub fn new(capacity: usize) -> Self {
        LruCache { capacity }
    }

    pub fn get(&mut self, key: i64) -> i64 {
        -1
    }

    pub fn put(&mut self, key: i64, value: i64) {}
}
