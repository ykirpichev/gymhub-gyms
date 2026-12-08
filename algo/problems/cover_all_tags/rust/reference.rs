use std::collections::HashMap;

// need[tag] counts how many more of each tag the window still needs (negative: spare copies).
// Grow on the right; while nothing is missing, record the window and shrink from the left.
pub fn solve(events: Vec<String>, required: Vec<String>) -> i64 {
    let mut need: HashMap<&str, i64> = HashMap::new();
    for tag in &required {
        *need.entry(tag.as_str()).or_insert(0) += 1;
    }
    let (mut missing, mut best, mut l) = (required.len() as i64, -1i64, 0usize);
    for r in 0..events.len() {
        let n = need.entry(events[r].as_str()).or_insert(0);
        if *n > 0 {
            missing -= 1;
        }
        *n -= 1;
        while missing == 0 {
            let len = (r - l + 1) as i64;
            if best == -1 || len < best {
                best = len;
            }
            let n = need.get_mut(events[l].as_str()).unwrap();
            *n += 1;
            if *n > 0 {
                missing += 1;
            }
            l += 1;
        }
    }
    best
}
