fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(ops: Vec<Vec<u64>>, d: usize, w: usize, conservative: i64) -> Vec<u64> {
    let mut table = vec![vec![0u64; w]; d];
    let mut col = vec![0usize; d];
    let mut out = Vec::new();
    for op in &ops {
        let h = mix64(op[1]);
        let mut est = u64::MAX;
        for r in 0..d {
            col[r] = (mix64(h.wrapping_add(r as u64)) % w as u64) as usize;
            est = est.min(table[r][col[r]]);
        }
        if op[0] == 1 {
            out.push(est);
            continue;
        }
        for r in 0..d {
            let cell = &mut table[r][col[r]];
            if conservative == 1 {
                *cell = (*cell).max(est + op[2]);
            } else {
                *cell += op[2];
            }
        }
    }
    out
}
