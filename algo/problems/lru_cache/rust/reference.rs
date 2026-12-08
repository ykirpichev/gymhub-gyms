use std::collections::HashMap;

const NONE: usize = usize::MAX;

// A hash map from key to a slot in a doubly linked list kept in vectors (prev/next indices):
// the head is the most recent key, the tail the least recent. Every operation is O(1).
pub struct LruCache {
    capacity: usize,
    slot: HashMap<i64, usize>,
    keys: Vec<i64>,
    values: Vec<i64>,
    prev: Vec<usize>,
    next: Vec<usize>,
    head: usize,
    tail: usize,
}

impl LruCache {
    pub fn new(capacity: usize) -> Self {
        LruCache {
            capacity,
            slot: HashMap::with_capacity(capacity + 1),
            keys: Vec::new(),
            values: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            head: NONE,
            tail: NONE,
        }
    }

    fn unlink(&mut self, i: usize) {
        let (p, n) = (self.prev[i], self.next[i]);
        if p != NONE { self.next[p] = n; } else { self.head = n; }
        if n != NONE { self.prev[n] = p; } else { self.tail = p; }
    }

    fn push_front(&mut self, i: usize) {
        self.prev[i] = NONE;
        self.next[i] = self.head;
        if self.head != NONE { self.prev[self.head] = i; }
        self.head = i;
        if self.tail == NONE { self.tail = i; }
    }

    pub fn get(&mut self, key: i64) -> i64 {
        match self.slot.get(&key) {
            Some(&i) => {
                self.unlink(i);
                self.push_front(i);
                self.values[i]
            }
            None => -1,
        }
    }

    pub fn put(&mut self, key: i64, value: i64) {
        if let Some(&i) = self.slot.get(&key) {
            self.values[i] = value;
            self.unlink(i);
            self.push_front(i);
            return;
        }
        let i = if self.slot.len() == self.capacity {
            // Full: reuse the least recent key's slot.
            let old = self.tail;
            self.unlink(old);
            self.slot.remove(&self.keys[old]);
            self.keys[old] = key;
            self.values[old] = value;
            old
        } else {
            self.keys.push(key);
            self.values.push(value);
            self.prev.push(NONE);
            self.next.push(NONE);
            self.keys.len() - 1
        };
        self.slot.insert(key, i);
        self.push_front(i);
    }
}
