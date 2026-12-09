use std::collections::BTreeMap;

fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(ops: Vec<Vec<u64>>, v: u64) -> Vec<i64> {
    let mut ring: BTreeMap<u64, i64> = BTreeMap::new();
    let mut out = Vec::new();
    for op in &ops {
        let u = op[1];
        match op[0] {
            0 => {
                for j in 0..v {
                    ring.insert(mix64(u * 1024 + j), u as i64);
                }
            }
            1 => {
                for j in 0..v {
                    ring.remove(&mix64(u * 1024 + j));
                }
            }
            _ => {
                let owner = ring.range(mix64(u)..).next().or_else(|| ring.iter().next()).map(|(_, &n)| n);
                out.push(owner.unwrap_or(-1));
            }
        }
    }
    out
}
