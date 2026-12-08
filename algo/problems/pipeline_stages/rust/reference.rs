fn stages_needed(costs: &[i64], limit: i64) -> usize {
    let (mut count, mut load) = (1usize, 0i64);
    for &c in costs {
        if load + c > limit {
            count += 1;
            load = 0;
        }
        load += c;
    }
    count
}

// Binary search the bottleneck, then front-load: each stage takes as many layers as fit,
// leaving one layer for every later stage.
pub fn solve(costs: Vec<i64>, stages: usize) -> (i64, Vec<usize>) {
    let mut lo = *costs.iter().max().unwrap();
    let mut hi: i64 = costs.iter().sum();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if stages_needed(&costs, mid) <= stages {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let n = costs.len();
    let mut sizes = Vec::with_capacity(stages);
    let mut i = 0;
    for s in 0..stages {
        let later = stages - s - 1;
        let (mut j, mut load) = (i, 0i64);
        while j < n - later && load + costs[j] <= lo {
            load += costs[j];
            j += 1;
        }
        sizes.push(j - i);
        i = j;
    }
    (lo, sizes)
}
