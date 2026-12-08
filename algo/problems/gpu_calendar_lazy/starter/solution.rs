// One operation, built by the tests. Keep this enum as is.
pub enum Op {
    Add(usize, usize, i64), // ["add", l, r, x]
    Max(usize, usize),      // ["max", l, r]
    Sum(usize, usize),      // ["sum", l, r]
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64> {
    vec![]
}
