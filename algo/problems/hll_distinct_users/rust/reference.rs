fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(items: Vec<u64>, p: u32, checkpoints: Vec<usize>) -> Vec<f64> {
    let m = 1usize << p;
    let mf = m as f64;
    let alpha = 0.7213 / (1.0 + 1.079 / mf);
    let mut reg = vec![0i32; m];
    let mut harmonic = mf;
    let mut zeros = m;
    let mut ci = 0;
    let mut out = Vec::new();
    for (i, &x) in items.iter().enumerate() {
        let h = mix64(x);
        let idx = (h >> (64 - p)) as usize;
        let rest = h << p;
        let rho = rest.leading_zeros().min(64 - p) as i32 + 1;
        if rho > reg[idx] {
            if reg[idx] == 0 {
                zeros -= 1;
            }
            harmonic += 2f64.powi(-rho) - 2f64.powi(-reg[idx]);
            reg[idx] = rho;
        }
        while ci < checkpoints.len() && checkpoints[ci] == i {
            let raw = alpha * mf * mf / harmonic;
            out.push(if raw <= 2.5 * mf && zeros > 0 { mf * (mf / zeros as f64).ln() } else { raw });
            ci += 1;
        }
    }
    out
}
