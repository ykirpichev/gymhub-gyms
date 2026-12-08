use std::collections::HashMap;

// Sliding window with a count per expert; shrink from the left while more than k are inside.
pub fn solve(experts: Vec<i64>, k: usize) -> usize {
    let mut count: HashMap<i64, usize> = HashMap::new();
    let (mut best, mut l) = (0usize, 0usize);
    for r in 0..experts.len() {
        *count.entry(experts[r]).or_insert(0) += 1;
        while count.len() > k {
            let old = experts[l];
            let c = count.get_mut(&old).unwrap();
            *c -= 1;
            if *c == 0 {
                count.remove(&old);
            }
            l += 1;
        }
        best = best.max(r - l + 1);
    }
    best
}
