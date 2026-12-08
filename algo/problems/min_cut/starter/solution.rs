// What you return. Keep this struct as is: the tests read it.
pub struct Cut {
    pub cost: i64,
    pub links: Vec<usize>, // indices into `links`, sorted
}

pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, src: usize, dst: usize) -> Cut {
    Cut { cost: 0, links: vec![] }
}
