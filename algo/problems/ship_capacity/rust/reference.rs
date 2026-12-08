// Days needed is monotone in the capacity: binary search the smallest capacity that needs <= days.
fn days_needed(weights: &[i64], capacity: i64) -> usize {
    let (mut days, mut load) = (1usize, 0i64);
    for &w in weights {
        if load + w > capacity {
            days += 1;
            load = 0;
        }
        load += w;
    }
    days
}

pub fn solve(weights: Vec<i64>, days: usize) -> i64 {
    let mut lo = *weights.iter().max().unwrap();
    let mut hi: i64 = weights.iter().sum();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if days_needed(&weights, mid) <= days {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
