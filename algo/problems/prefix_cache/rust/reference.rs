use std::collections::{BTreeMap, HashMap};

// Recency as a counter: every use gets a new stamp. `order` maps stamp -> key, so its first
// entry is the least recently used; `entries` maps key -> (stamp, tokens). O(log n) per call.
pub struct PrefixCache {
    capacity: i64,
    used: i64,
    clock: u64,
    order: BTreeMap<u64, String>,
    entries: HashMap<String, (u64, i64)>,
}

impl PrefixCache {
    pub fn new(capacity: i64) -> Self {
        PrefixCache { capacity, used: 0, clock: 0, order: BTreeMap::new(), entries: HashMap::new() }
    }

    pub fn get(&mut self, key: &str) -> i64 {
        let clock = self.clock + 1;
        match self.entries.get_mut(key) {
            Some(entry) => {
                let key = self.order.remove(&entry.0).unwrap();
                entry.0 = clock;
                self.order.insert(clock, key);
                self.clock = clock;
                entry.1
            }
            None => -1,
        }
    }

    pub fn put(&mut self, key: &str, tokens: i64) -> Vec<String> {
        if let Some((stamp, size)) = self.entries.remove(key) {
            self.order.remove(&stamp);
            self.used -= size;
        }
        let mut evicted = Vec::new();
        if tokens > self.capacity {
            return evicted;
        }
        while self.used + tokens > self.capacity {
            let (&stamp, _) = self.order.iter().next().unwrap();
            let old = self.order.remove(&stamp).unwrap();
            self.used -= self.entries.remove(&old).unwrap().1;
            evicted.push(old);
        }
        self.clock += 1;
        self.order.insert(self.clock, key.to_string());
        self.entries.insert(key.to_string(), (self.clock, tokens));
        self.used += tokens;
        evicted
    }
}
