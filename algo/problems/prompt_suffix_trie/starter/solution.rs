// What you return. Keep this struct as is: the tests read it.
pub struct Answer {
    pub distinct: i64,    // distinct non-empty substrings
    pub counts: Vec<i64>, // occurrences of each query
}

pub fn solve(text: String, queries: Vec<String>) -> Answer {
    Answer { distinct: 0, counts: vec![] }
}
