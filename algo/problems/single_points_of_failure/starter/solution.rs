// What you return. Keep this struct as is: the tests read it.
pub struct Answer {
    pub bridges: Vec<(usize, usize)>, // sorted, each with u < v
    pub cut_vertices: Vec<usize>,     // sorted
}

pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Answer {
    Answer { bridges: vec![], cut_vertices: vec![] }
}
