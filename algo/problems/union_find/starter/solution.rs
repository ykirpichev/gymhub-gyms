// One operation, built by the tests from ["union", a, b] or ["same", a, b]. Keep this enum as is.
pub enum Op {
    Union(usize, usize),
    Same(usize, usize),
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<bool> {
    vec![]
}
