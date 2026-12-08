// One operation, built by the tests. Keep this enum as is.
pub enum Op {
    Insert(usize, i64),    // ["insert", pos, value]
    Erase(usize),          // ["erase", pos]
    Reverse(usize, usize), // ["reverse", l, r]
    Sum(usize, usize),     // ["sum", l, r]
}

pub fn solve(tokens: Vec<i64>, ops: Vec<Op>) -> Vec<i64> {
    vec![]
}
