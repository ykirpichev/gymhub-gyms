// One operation, built by the tests. Keep this enum as is.
pub enum Op {
    Add(usize, i64),   // ["add", i, d]
    Sum(usize, usize), // ["sum", l, r]
    Find(i64),         // ["find", k]
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64> {
    vec![]
}
