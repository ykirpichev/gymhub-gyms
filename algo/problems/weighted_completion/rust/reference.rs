// Ratio rule: run jobs by weight/minutes, largest first. Compare w_a*l_b with w_b*l_a, no division.
pub fn solve(mut jobs: Vec<(i64, i64)>) -> i64 {
    jobs.sort_by(|a, b| (b.0 * a.1).cmp(&(a.0 * b.1)));
    let mut total = 0;
    let mut clock = 0;
    for &(weight, minutes) in &jobs {
        clock += minutes;
        total += weight * clock;
    }
    total
}
